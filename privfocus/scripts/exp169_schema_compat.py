"""Versioned decoder-only, value-equivalent schema adapter for EXP169.

The phase-2 canonical schema and final response validator are unchanged.
All distinct ordered predictor pairs replace unsupported uniqueItems.
"""
import copy
import itertools
import json
from pathlib import Path
import time

import exp169_public_rag as R


def decoder_schema(public_schema):
    result = copy.deepcopy(R.response_schema(public_schema))
    names = [c['name'] for c in public_schema['columns']
             if c['name'] != public_schema['target']]
    candidates = result['properties']['candidates']
    if len(names) < 2:
        # The original schema cannot admit a candidate with two distinct names.
        result['properties']['candidates'] = dict(type='array', maxItems=0)
    else:
        candidates['items']['properties']['columns'] = dict(anyOf=[
            dict(type='array', minItems=2, maxItems=2,
                 prefixItems=[dict(type='string', const=first),
                              dict(type='string', enum=[n for n in names if n != first])],
                 items=False)
            for first in names])
    return result


def verify(output_dir):
    """Compile every schema using pinned tokenizer/XGrammar; no GPU access."""
    import os
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    import jsonschema
    import xgrammar as xgr
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    from vllm.v1.structured_output.backend_xgrammar import validate_xgrammar_grammar
    from exp169_gpu4_numeric import fixture

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(
        str(R.OUT / 'runtime/models/qwen27b-fp8'), local_files_only=True,
        trust_remote_code=False)
    info = xgr.TokenizerInfo.from_huggingface(tokenizer)
    compiler = xgr.GrammarCompiler(info, max_threads=2)
    schemas = [(d, R.read(R.OUT / 'public' / d / 'schema.json')) for d in R.INPUTS]
    schemas += [('fixture_' + kind, fixture(kind)[0])
                for kind in ('positive', 'empty', 'injection')]
    rows = []
    for label, public in schemas:
        canonical = R.response_schema(public)
        adapted = decoder_schema(public)
        jsonschema.Draft202012Validator.check_schema(canonical)
        jsonschema.Draft202012Validator.check_schema(adapted)
        original_validator = jsonschema.Draft202012Validator(canonical)
        adapted_validator = jsonschema.Draft202012Validator(adapted)
        # Exactly the vLLM backend validator that previously rejected uniqueItems.
        params = SamplingParams(structured_outputs=StructuredOutputsParams(json=adapted))
        validate_xgrammar_grammar(params)
        compiled = compiler.compile_json_schema(adapted)
        names = [c['name'] for c in public['columns'] if c['name'] != public['target']]
        cand = dict(columns=[], relation_type='M', reason='Public schema test.',
                    support_kind='inference', rank=1,
                    evidence=[dict(chunk_id='test', quote='Public test.')])
        count = 0
        tests = [list(p) for p in itertools.product(names + [public['target'], '__invalid__'], repeat=2)]
        tests += [[], [names[0]], [names[0]] * 3, [0, names[0]]]
        for pair in tests:
            value = dict(dataset=public['dataset'], candidates=[dict(cand, columns=pair)])
            before, after = original_validator.is_valid(value), adapted_validator.is_valid(value)
            assert before == after, (label, pair, before, after)
            count += 1
        # Exercise actual compiled grammar on positive and adversarial JSON strings.
        samples = [(dict(dataset=public['dataset'], candidates=[]), True),
                   (dict(dataset=public['dataset'], candidates=[dict(cand, columns=[names[0], names[0]])]), False),
                   (dict(dataset=public['dataset'], candidates=[dict(cand, columns=[names[0], public['target']])]), False)]
        if len(names) >= 2:
            for pair in ([names[0], names[1]], [names[1], names[0]]):
                samples.append((dict(dataset=public['dataset'], candidates=[dict(cand, columns=pair)]), True))
        for obj, expected in samples:
            matcher = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
            accepted = matcher.accept_string(json.dumps(obj))
            assert bool(accepted and matcher.is_terminated()) == expected, (label, obj)
        R.write(output_dir / (label + '.json'), dict(canonical=canonical, decoder=adapted))
        row = dict(label=label, schema_equivalence_cases=count,
                   actual_compiled_grammar_cases=len(samples),
                   vllm_backend_validation=True, tokenizer_compile=True, passed=True)
        rows.append(row)
        print(json.dumps(row), flush=True)
    report = dict(passed=True, checked_kst=R.now(), rows=rows,
                  equivalent_value_constraints=True,
                  unchanged_final_validator=True, unchanged_public_prompts=True,
                  gpu_execution=False, new_private_queries=0,
                  elapsed_seconds=time.monotonic() - started)
    R.write(output_dir / 'verification.json', report)
    return report


if __name__ == '__main__':
    import sys
    print(json.dumps(verify(sys.argv[1]), ensure_ascii=False))
