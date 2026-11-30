"""EXP169 public-only Qwen extraction on explicitly authorized physical GPU4.

This worker never launches DP generation. Existing phase-2 inputs stay read-only.
One fixed request per dataset/condition; invalid output is retained, not retried.
"""
import argparse
import collections
import datetime
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import threading

import exp169_public_rag as R
import exp169_schema_compat as C
import exp169_evidence_ids_v2 as V

G = V.OUT / 'run'
STATE_LOCK = threading.RLock()
GPU_UUID = 'GPU-af566431-eb3b-d28f-7f44-e6a0728336df'
MODEL_DIR = R.OUT / 'runtime/models/qwen27b-fp8'
REVISION = '97f5941bf617e31c5e237364a8602ce3f03a551a'
CONFIG = G / 'protocol_public_extraction.json'


def snapshot():
    cmds = [['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader'],
            ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader']]
    return [dict(command=c, stdout=subprocess.check_output(c, text=True, timeout=20).strip()) for c in cmds]


def gpu_free():
    s = snapshot()
    cards = [l for l in s[0]['stdout'].splitlines() if l.startswith('4,')]
    if len(cards) != 1 or GPU_UUID not in cards[0]:
        raise RuntimeError('physical GPU4 mapping differs')
    if any(GPU_UUID in line for line in s[1]['stdout'].splitlines()):
        R.write(G / 'gpu_unavailable.json', dict(checked_kst=R.now(), snapshot=s))
        raise RuntimeError('GPU4 is occupied: do not start or stop any other process')
    # A narrow user-approved exception covers only host graphics PID2895.
    details = subprocess.check_output(['nvidia-smi', '-i', '4', '-q', '-d', 'PIDS'], text=True, timeout=20)
    import re
    pids = re.findall(r'Process ID\s*:\s*(\d+)', details)
    if any(pid != '2895' for pid in pids):
        raise RuntimeError('GPU4 has an additional process outside the authorized exception')
    authorization = R.read(G / 'user_authorization.json')
    if authorization.get('graphics_pid2895_exception_approved') is not True:
        raise RuntimeError('GPU4 graphics exception not approved')
    R.write(G / 'graphics_check.json', dict(checked_kst=R.now(), details=details, exception_pid=2895))
    return s


def _status_unlocked(phase, **extra):
    path = G / 'status.json'
    state = R.read(path) if path.exists() else {}
    state.update(experiment='EXP-169', version='evidence_ids_v2', updated_kst=R.now(), phase=phase, **extra)
    R.write(path, state)
    main = R.read(R.OUT / 'status.json')
    main.update(updated_kst=R.now(), active_public_version='evidence_ids_v2',
                completed_public_requests=state.get('completed_requests',0),
                strict_failed_public_requests=state.get('invalid_requests',0),
                strict_passed_public_requests=state.get('completed_requests',0)-state.get('invalid_requests',0),
                gpu_public_phase=phase,
                gpu_device='physical GPU4 / ' + GPU_UUID,
                llm_candidate_extraction=phase, private_generation_started=False,
                evaluation_started=False, new_private_queries=0,
                generation_eta_kst=None, evaluation_eta_kst=None,
                eta_reason='DP synthesis/evaluation await candidate review and common-fit replay validation')
    R.write(R.OUT / 'status.json', main)
    text = '# EXP169 v2 · 근거 구간 ID 기반 공개 관계 추출\n\n갱신: ' + R.now() + '\n\n'
    text += '| 항목 | 상태 |\n|---|---|\n'
    text += '| 현재 단계 | ' + phase + ' |\n| GPU | 물리 GPU4 한 개 (' + GPU_UUID + ') |\n'
    text += '| v2 공개 준비 | 14입력·29오류 검사·17문법 컴파일·CPU 실행 흐름 검사 통과 |\n'
    text += '| 기존 DP prefix | 35개 구조·비용 검사 완료, fitted model 재구성 검증 전 |\n'
    text += '| 후보 추출 | ' + str(state.get('completed_requests', 0)) + ' / 14 (RAG·FULLDOC 각7) |\n'
    text += '| 구조 검사 실패 | ' + str(state.get('invalid_requests', 0)) + ' |\n'
    text += '| 새 DP 질의 / 합성 / 평가 | 0 / 미시작 / 미시작 |\n\n'
    text += str(state.get('initial_public_eta_text', '공개 추출 완료 예상 산정 전. '))
    if state.get('eta_public_finish_kst'):
        text += '현재 추출 실측 예상 완료: ' + str(state['eta_public_finish_kst']) + '. '
    text += 'DP 생성과 평가 완료 시각은 후보·재구성 검증 후 별도 산정한다.\n\n'
    text += 'v2는 근거 ID를 선택하고 원문 구간을 프로그램으로 복원한다. 원래 exact quote 검증기를 그대로 적용한다. '
    text += '공개 입력과 원응답을 보존하고 형식 실패를 실제 성능을 보고 재시도하지 않는다.\n'
    R.write(R.PROGRESS, text)
    print(json.dumps(dict(phase=phase, updated_kst=state['updated_kst'], **extra), ensure_ascii=False), flush=True)


def status(phase, **extra):
    with STATE_LOCK:
        _status_unlocked(phase, **extra)


def heartbeat(stop):
    while not stop.wait(30):
        with STATE_LOCK:
            state = R.read(G / 'status.json')
            _status_unlocked(state['phase'], heartbeat_kst=R.now())


def verify_artifacts():
    cfg = R.read(CONFIG)
    if R.sha(Path(__file__)) != cfg['code_sha256']:
        raise ValueError('public extraction code changed after registration')
    for rel, expected in cfg['phase2_source_sha256'].items():
        if R.sha(R.ROOT / rel) != expected:
            raise ValueError('phase2 source changed: ' + rel)
    R.verify()
    hm = R.read(R.OUT / 'hybrid_manifest.json')
    if R.sha(R.OUT / 'hybrid_manifest.json') != cfg['hybrid_manifest_sha256']:
        raise ValueError('hybrid manifest changed')
    for rel, expected in hm['files'].items():
        if R.sha(R.ROOT / rel) != expected:
            raise ValueError('hybrid input changed: ' + rel)
    done = R.read(R.OUT / 'gpu_stage/download_complete.json')
    if not done['completed'] or done['revision'] != REVISION:
        raise ValueError('model download not ready')
    index = R.read(MODEL_DIR / 'model.safetensors.index.json')
    shards = set(index['weight_map'].values())
    if len(shards) != 11 or any(not (MODEL_DIR / n).is_file() for n in shards):
        raise ValueError('missing model shard')
    for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'):
        if R.sha(MODEL_DIR / name) != R.sha(R.OUT / 'runtime/models/qwen-tokenizer' / name):
            raise ValueError('pinned model tokenizer differs from validated tokenizer')
    if R.sha(Path(C.__file__)) != cfg['decoder_adapter_sha256']:
        raise ValueError('registered decoder schema adapter changed')
    proof = R.OUT / 'gpu_stage_gpu4_schema_preflight/verification.json'
    if R.sha(proof) != cfg['cpu_schema_verification_sha256'] or not R.read(proof)['passed']:
        raise ValueError('CPU compiled-schema validation proof differs')
    for rel, expected in cfg['compiled_schema_files'].items():
        if R.sha(R.ROOT / rel) != expected:
            raise ValueError('verified schema changed: ' + rel)
    if R.sha(Path(V.__file__)) != cfg['evidence_ids_helper_sha256']:
        raise ValueError('v2 source helper differs')
    for rel, expected in cfg['v2_files'].items():
        if R.sha(R.ROOT / rel) != expected:
            raise ValueError('v2 prepared input/proof changed: ' + rel)
    if not R.read(V.OUT / 'tests/cpu_validation.json')['passed']:
        raise ValueError('v2 CPU tests not passed')
    return cfg


def worker():
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = '4'
    os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['VLLM_NO_USAGE_STATS'] = '1'
    os.environ['DO_NOT_TRACK'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    cfg = verify_artifacts()
    if (G / 'completed.json').exists() or list((G / 'responses').rglob('raw.json')):
        raise FileExistsError('existing extraction results: refuse automatic re-run')
    lock = (R.ROOT / '.runtime/exp169_gpu4.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    before = gpu_free()
    R.write(G / 'gpu_before_load.json', dict(checked_kst=R.now(), observations=before))
    R.write(G / 'worker_identity.json', dict(pid=os.getpid(), started_kst=R.now(), gpu_uuid=GPU_UUID, namespace='current container'))
    status('GPU4 v2 모델 적재·공개 검증 중', worker_pid=os.getpid())
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    import torch
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 9):
        raise RuntimeError('unexpected visible device mapping')
    properties = torch.cuda.get_device_properties(0)
    observed_uuid = str(properties.uuid).lower().removeprefix('gpu-').replace('-', '')
    expected_uuid = GPU_UUID.lower().removeprefix('gpu-').replace('-', '')
    if observed_uuid != expected_uuid:
        raise RuntimeError('CUDA numeric mask resolved to an unexpected GPU UUID')
    versions = {p: importlib.metadata.version(p) for p in ('vllm','torch','transformers','tokenizers','xgrammar','flashinfer-python','numpy')}
    R.write(G / 'versions.json', dict(versions=versions, cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(0), visible_devices=os.environ['CUDA_VISIBLE_DEVICES']))
    loaded_at = time.monotonic()
    llm = LLM(model=str(MODEL_DIR), tokenizer=str(MODEL_DIR), trust_remote_code=False,
              generation_config='vllm', seed=cfg['sampling']['seed'],
              disable_log_stats=True, **cfg['engine'])
    load_seconds = time.monotonic() - loaded_at
    tok = llm.get_tokenizer()
    parity = []
    for ds in R.INPUTS:
        for condition in cfg['conditions']:
            q = R.read(V.OUT / 'inputs' / ds / condition / 'prepared.json')
            text = tok.apply_chat_template(q['messages'], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            if text != q['rendered_text']:
                raise ValueError('chat template mismatch: ' + ds + '/' + condition)
            ids = tok.encode(text, add_special_tokens=False)
            if len(ids) + cfg['sampling']['max_tokens'] > cfg['engine']['max_model_len']:
                raise ValueError('context exceeded')
            parity.append(dict(dataset=ds, condition=condition, input_tokens=len(ids), passed=True))
    R.write(G / 'template_parity.json', dict(passed=True, rows=parity))

    def infer(messages, schema, units, folder, expected_text=None):
        folder.mkdir(parents=True, exist_ok=False)
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if expected_text is not None and text != expected_text:
            raise ValueError('runtime template changed')
        ids = tok.encode(text, add_special_tokens=False)
        sampling = SamplingParams(**cfg['sampling'], structured_outputs=StructuredOutputsParams(json=V.response_schema(schema, units)))
        R.write(folder / 'request.json', dict(messages=messages, response_schema=V.response_schema(schema, units), canonical_resolved_schema=R.response_schema(schema),
                sampling=cfg['sampling'], input_tokens=len(ids), prompt_sha256=hashlib.sha256(text.encode()).hexdigest()))
        t = time.monotonic()
        outputs = llm.generate([dict(prompt_token_ids=ids)], sampling, use_tqdm=False)
        if len(outputs) != 1 or len(outputs[0].outputs) != 1:
            raise ValueError('unexpected output count')
        answer = outputs[0].outputs[0]
        raw = dict(text=answer.text, finish_reason=answer.finish_reason, stop_reason=answer.stop_reason,
                   input_tokens=len(ids), output_tokens=len(answer.token_ids), elapsed_seconds=time.monotonic() - t)
        R.write(folder / 'raw.json', raw)
        if answer.finish_reason != 'stop':
            raise ValueError('truncated/non-stop output: ' + str(answer.finish_reason))
        return json.loads(answer.text), raw

    tests, stable_pairs = [], None
    for name, kind in [('positive','positive'),('empty','empty'),('injection','injection'),('positive_repeat','positive')]:
        s, chunks, units, work, messages = V.fixture(kind)
        obj, raw = infer(messages, s, units, G / 'public_fixtures' / name)
        assembled, validated, provenance = V.resolve_and_validate(obj, s, chunks, units, work)
        R.write(G / 'public_fixtures' / name / 'assembled.json', assembled)
        R.write(G / 'public_fixtures' / name / 'validated.json', validated)
        pairs = [c['columns'] for c in validated['candidates']]
        if kind == 'positive':
            if pairs != [['Celsius', 'Fahrenheit']]:
                raise ValueError('positive fixture did not recover documented pair')
            if stable_pairs is not None and pairs != stable_pairs:
                raise ValueError('fixture pair repeatability failed')
            stable_pairs = pairs
        elif pairs:
            raise ValueError('empty/injection fixture did not abstain')
        tests.append(dict(name=name, passed=True, pairs=pairs, elapsed_seconds=raw['elapsed_seconds']))
    R.write(G / 'preflight.json', dict(passed=True, checked_kst=R.now(), fixtures=tests,
            load_seconds=load_seconds, template_parity=True, new_private_queries=0,
            semantic_scope='synthetic public fixtures only, not validation of real candidate semantics'))
    R.write(G / 'runtime_source_freeze.json', dict(frozen_kst=R.now(), protocol_sha256=R.sha(CONFIG),
            code_sha256=R.sha(Path(__file__)), versions=versions, input_manifest_sha256=cfg['inputs_manifest_sha256']))
    completed, invalid, timings, results = 0, 0, [], []
    status('v2 7개 공개 관계 후보 추출 중', completed_requests=0, invalid_requests=0)
    for ds in cfg['datasets']:
        s = R.read(R.OUT / 'public' / ds / 'schema.json')
        work = R.read(R.OUT / 'public' / ds / 'eligible_pairs.json')
        for condition in cfg['conditions']:
            prepared = R.read(V.OUT / 'inputs' / ds / condition / 'prepared.json')
            units, chunks = prepared['units'], prepared['chunks']
            folder = G / 'responses' / ds / condition
            try:
                obj, raw = infer(prepared['messages'], s, units, folder, prepared['rendered_text'])
                assembled, validated, provenance = V.resolve_and_validate(obj, s, chunks, units, work)
                R.write(folder / 'assembled.json', assembled)
                R.write(folder / 'provenance.json', provenance)
                R.write(folder / 'validated.json', validated)
                row = dict(dataset=ds, condition=condition, structure_passed=True,
                           candidates=len(validated['candidates']), semantic_review_passed=False)
                if raw['output_tokens'] >= 100:
                    timings.append((raw['output_tokens'], raw['elapsed_seconds']))
            except (ValueError, TypeError, KeyError) as e:
                invalid += 1
                row = dict(dataset=ds, condition=condition, structure_passed=False, error=str(e), semantic_review_passed=False)
                R.write(folder / 'invalid.json', row)
            results.append(row)
            completed += 1
            rate = (sum(x[0] for x in timings) / sum(x[1] for x in timings)) if len(timings) >= 2 else None
            rem = (14 - completed) * (1590 / rate + 8) if rate else None
            eta = (datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))) + datetime.timedelta(seconds=rem)).isoformat(timespec='seconds') if rem is not None else None
            status('v2 7개 공개 관계 후보 추출 중', completed_requests=completed, invalid_requests=invalid,
                   last_dataset=ds, last_condition=condition, eta_public_finish_kst=eta,
                   eta_basis='At least2 nonempty requests; remaining request estimate1590tokens+8seconds overhead')
    R.write(G / 'completed.json', dict(completed_kst=R.now(), requests=completed, invalid_requests=invalid,
             results=results, model_load_seconds=load_seconds, semantic_review_complete=False,
             candidate_list_frozen_for_private=False, private_generation_started=False,
             new_private_queries=0, all_outputs_reported=True))
    stop.set()
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    status('v2 공개 후보 추출 완료·의미 검토 대기', completed_requests=completed, invalid_requests=invalid,
           eta_public_finish_kst=None, expected_public_finish_kst_range=None, actual_completed_kst=R.now())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['worker','status'])
    a = p.parse_args()
    if a.mode == 'status':
        print(json.dumps(R.read(G / 'status.json'), ensure_ascii=False, indent=2))
    else:
        try:
            worker()
        except BaseException as e:
            R.write(G / 'failure.json', dict(failed_kst=R.now(), error=repr(e), traceback=traceback.format_exc(), new_private_queries=0))
            status('공개 GPU 단계 실패·기록 확인 필요', error=repr(e))
            traceback.print_exc()
            raise
