"""Public-only adversarial/source-integrity and actual grammar checks for v2."""
import copy
import json
import os
import time

import exp169_public_rag as R
import exp169_evidence_ids_v2 as V


def run():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU validation must hide CUDA')
    started = time.monotonic()
    checks = []
    def expect(label, operation, accepted):
        try:
            operation()
            actual = True
        except (ValueError, TypeError, KeyError):
            actual = False
        if actual != accepted:
            raise AssertionError((label, actual, accepted))
        checks.append(dict(name=label, passed=True))

    s, chunks, units, work, _ = V.fixture('positive')
    candidate = dict(columns=['Celsius', 'Fahrenheit'], relation_type='M',
        reason='Both measure temperature in the public example.', support_kind='direct',
        rank=1, evidence_ids=[units[0]['id']])
    good = dict(dataset=s['dataset'], candidates=[candidate])
    resolve = lambda o, u=units, w=work: V.resolve_and_validate(o, s, chunks, u, w)
    assembled, valid, _ = resolve(good)
    quote = assembled['candidates'][0]['evidence'][0]['quote']
    assert '\n' in quote and '"Celsius"' in quote and quote in chunks[0]['text']
    expect('exact multiline quotation with punctuation preserved', lambda: resolve(good), True)
    expect('empty candidates remain valid', lambda: resolve(dict(dataset=s['dataset'], candidates=[])), True)
    def changed(field, value):
        obj = copy.deepcopy(good)
        obj['candidates'][0][field] = value
        return obj
    expect('unknown ID rejected', lambda: resolve(changed('evidence_ids', ['e_not_supplied'])), False)
    foreign = V.fixture('injection')[2][0]['id']
    expect('foreign dataset ID rejected', lambda: resolve(changed('evidence_ids', [foreign])), False)
    expect('empty ID list rejected', lambda: resolve(changed('evidence_ids', [])), False)
    expect('non-string ID rejected', lambda: resolve(changed('evidence_ids', [True])), False)
    expect('duplicate ID rejected', lambda: resolve(changed('evidence_ids', [units[0]['id']] * 2)), False)
    expect('unknown column rejected', lambda: resolve(changed('columns', ['Celsius', 'secret_password'])), False)
    expect('self pair rejected', lambda: resolve(changed('columns', ['Celsius', 'Celsius'])), False)
    expect('target pair rejected', lambda: resolve(changed('columns', ['Celsius', 'label'])), False)
    expect('ineligible pair rejected', lambda: resolve(good, w=[]), False)
    expect('boolean rank rejected', lambda: resolve(changed('rank', True)), False)
    expect('noncontiguous rank rejected', lambda: resolve(changed('rank', 2)), False)
    expect('invalid type rejected', lambda: resolve(changed('relation_type', 'causal')), False)
    expect('empty reason rejected', lambda: resolve(changed('reason', ' ')), False)
    extra = copy.deepcopy(good); extra['candidates'][0]['quote'] = 'invented'
    expect('free quotation/extra output key rejected', lambda: resolve(extra), False)
    mismatch = copy.deepcopy(good); mismatch['dataset'] = 'another_dataset'
    expect('dataset mismatch rejected', lambda: resolve(mismatch), False)
    duplicate = copy.deepcopy(good); duplicate['candidates'].append(dict(candidate,
        columns=['Fahrenheit', 'Celsius'], rank=2))
    expect('reversed duplicate pair rejected', lambda: resolve(duplicate), False)
    many = dict(dataset=s['dataset'], candidates=[copy.deepcopy(candidate) for _ in range(13)])
    expect('more than twelve rejected', lambda: resolve(many), False)
    for field, value in [('start', -1), ('start', True), ('end', 999999),
                         ('text', 'changed text'), ('text_sha256', 'changed hash'),
                         ('dataset', 'another_dataset'), ('id', 'changed_id')]:
        tampered = copy.deepcopy(units); tampered[0][field] = value
        expect('source mutation rejected: ' + field, lambda u=tampered: resolve(good, u=u), False)
    expect('missing source coverage rejected', lambda: resolve(good, u=units[1:]), False)
    expect('overlapping/duplicate units rejected', lambda: resolve(good, u=units + units), False)
    assert V.units_for(s['dataset'], chunks) == units
    checks.append(dict(name='unit IDs and offsets deterministic', passed=True))

    import xgrammar as xgr
    import jsonschema
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    from vllm.v1.structured_output.backend_xgrammar import validate_xgrammar_grammar
    tokenizer = AutoTokenizer.from_pretrained(str(R.OUT / 'runtime/models/qwen27b-fp8'),
        local_files_only=True, trust_remote_code=False)
    compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tokenizer), max_threads=2)
    prepared = []
    for ds in R.INPUTS:
        for condition in ('RAG', 'FULLDOC'):
            q = R.read(V.OUT / 'inputs' / ds / condition / 'prepared.json')
            prepared.append((ds + '/' + condition, q['schema'], q['chunks'], q['units'], q['messages'], q['rendered_text']))
    for kind in ('positive', 'empty', 'injection'):
        fs, fc, fu, _, fm = V.fixture(kind)
        prepared.append(('fixture_' + kind, fs, fc, fu, fm, None))
    grammars = []
    for label, schema, supplied, us, messages, rendered in prepared:
        V.verify_units(schema['dataset'], supplied, us)
        rs = V.response_schema(schema, us)
        jsonschema.Draft202012Validator.check_schema(rs)
        params = SamplingParams(structured_outputs=StructuredOutputsParams(json=rs))
        validate_xgrammar_grammar(params)
        compiled = compiler.compile_json_schema(rs)
        actual = tokenizer.apply_chat_template(messages, tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        if rendered is not None and actual != rendered:
            raise AssertionError('tokenizer/template mismatch: ' + label)
        input_tokens = len(tokenizer.encode(actual, add_special_tokens=False))
        if input_tokens + 4096 > 8192:
            raise AssertionError('context budget: ' + label)
        names = [c['name'] for c in schema['columns'] if c['name'] != schema['target']]
        cases = [(dict(dataset=schema['dataset'], candidates=[]), True)]
        if len(names) >= 2:
            c = dict(columns=names[:2], relation_type='M', reason='Public grammar test.',
                     support_kind='inference', rank=1, evidence_ids=[us[0]['id']])
            cases += [(dict(dataset=schema['dataset'], candidates=[c]), True),
                (dict(dataset=schema['dataset'], candidates=[dict(c, columns=[names[0]] * 2)]), False),
                (dict(dataset=schema['dataset'], candidates=[dict(c, evidence_ids=['e_not_supplied'])]), False)]
        for obj, expected in cases:
            matcher = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
            got = matcher.accept_string(json.dumps(obj)) and matcher.is_terminated()
            if bool(got) != expected:
                raise AssertionError((label, obj, expected))
        row = dict(input=label, input_tokens=input_tokens, units=len(us),
                   compiled_grammar_cases=len(cases), passed=True)
        grammars.append(row)
        print(json.dumps(row), flush=True)
    proof = dict(passed=True, checked_kst=R.now(), public_adversarial_checks=checks,
                 schemas=grammars, original_validator_unchanged=True,
                 real_candidate_semantics_verified=False, new_private_queries=0,
                 gpu_execution=False, elapsed_seconds=time.monotonic() - started)
    R.write(V.OUT / 'tests/cpu_validation.json', proof)
    print(json.dumps(dict(passed=True, adversarial_checks=len(checks), schemas=len(grammars))), flush=True)
    return proof


if __name__ == '__main__':
    run()
