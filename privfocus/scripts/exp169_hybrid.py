"""CPU-only BGE-M3 official ONNX + BM25/RRF and Qwen tokenizer preflight.

Does not download Qwen weights, start a GPU, call an LLM, or read private data.
The official ONNX graph yields normalized dense vectors; its output contract
is checked on public fixtures before use. No alternate quantized model used.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import exp169_public_rag as R


def download():
    from huggingface_hub import snapshot_download
    revs = {r['repo']: r['revision'] for r in R.read(R.OUT / 'runtime/model_revisions.json')}
    for repo, patterns, name in [
        (R.EMBEDDER, ['onnx/*', 'README.md', 'LICENSE'], 'bge-m3'),
        (R.MODEL, ['tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'README.md', 'LICENSE'], 'qwen-tokenizer'),
    ]:
        print('Downloading pinned public files:', repo, revs[repo], flush=True)
        path = snapshot_download(repo, revision=revs[repo], allow_patterns=patterns,
                                 local_dir=R.OUT / 'runtime/models' / name, token=False, max_workers=2)
        print('Public files ready:', path, flush=True)
    R.write(R.OUT / 'runtime/model_files.json', dict(checked_kst=R.now(), files={
        str(p.relative_to(R.ROOT)): R.sha(p) for p in (R.OUT / 'runtime/models').rglob('*')
        if p.is_file() and '.cache' not in p.parts}, qwen_weights_downloaded=False))


class Encoder:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        base = R.OUT / 'runtime/models/bge-m3/onnx'
        self.tok = Tokenizer.from_file(str(base / 'tokenizer.json'))
        self.tok.no_truncation()
        self.tok.enable_padding(pad_id=1, pad_token='<pad>')
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(base / 'model.onnx'), sess_options=so,
                                           providers=['CPUExecutionProvider'])
        if self.session.get_providers() != ['CPUExecutionProvider']:
            raise ValueError('CPU provider required')
        self.contract = dict(inputs=[(i.name, i.type, i.shape) for i in self.session.get_inputs()],
                             outputs=[(i.name, i.type, i.shape) for i in self.session.get_outputs()],
                             providers=self.session.get_providers())
        print('Official ONNX graph contract:', self.contract, flush=True)

    def encode(self, texts):
        import numpy as np
        result = []
        for text in texts:
            e = self.tok.encode(text)
            if len(e.ids) > 8192:
                raise ValueError('BGE input exceeds 8192 tokens; no silent truncation')
            inputs = {'input_ids': np.array([e.ids], dtype=np.int64),
                      'attention_mask': np.array([e.attention_mask], dtype=np.int64)}
            names = {i.name for i in self.session.get_inputs()}
            if 'token_type_ids' in names:
                inputs['token_type_ids'] = np.array([e.type_ids], dtype=np.int64)
            if set(inputs) != names:
                raise ValueError('unrecognized BGE ONNX input contract')
            outputs = dict(zip([o.name for o in self.session.get_outputs()], self.session.run(None, inputs)))
            # The pinned official export provides both token_embeddings and
            # sentence_embedding. Check that its pooling agrees with BGE CLS.
            if set(outputs) != {'token_embeddings', 'sentence_embedding'}:
                raise ValueError('unsupported official ONNX output; inspect before adapting')
            tok = outputs['token_embeddings']
            sent = outputs['sentence_embedding']
            if tok.ndim != 3 or tok.shape[0] != 1 or tok.shape[2] != 1024 or sent.shape != (1, 1024):
                raise ValueError('unexpected BGE output shape')
            vec = tok[0, 0].astype(np.float32)
            norm = np.linalg.norm(vec)
            if not np.isfinite(vec).all() or not norm > 0:
                raise ValueError('invalid BGE vector')
            snorm = np.linalg.norm(sent[0])
            if not snorm > 0 or not np.allclose(vec / norm, sent[0] / snorm, atol=1e-5):
                raise ValueError('official sentence embedding does not match CLS pooling')
            result.append(vec / norm)
        return np.array(result, dtype=np.float32)


def render_prompt(messages, tokenizer_dir):
    from jinja2 import Environment, StrictUndefined
    from tokenizers import Tokenizer
    cfg = R.read(tokenizer_dir / 'tokenizer_config.json')
    template = (tokenizer_dir / 'chat_template.jinja').read_text()
    env = Environment(undefined=StrictUndefined, extensions=['jinja2.ext.loopcontrols'])
    def raise_exception(message):
        raise ValueError(message)
    env.globals['raise_exception'] = raise_exception
    text = env.from_string(template).render(messages=messages, tools=None,
          add_generation_prompt=True, enable_thinking=False,
          bos_token=cfg.get('bos_token', ''), eos_token=cfg.get('eos_token', ''))
    tok = Tokenizer.from_file(str(tokenizer_dir / 'tokenizer.json'))
    tok.no_truncation()
    return text, len(tok.encode(text, add_special_tokens=False).ids)


def run():
    import numpy as np
    R.verify()
    if (R.OUT / 'tests/hybrid_validation.json').exists():
        raise FileExistsError('hybrid output exists; preserve before re-running')
    started = time.monotonic()
    encoder = Encoder()
    fixture = ['The number of pages visited in a session.',
               'A count of page visits during a browsing session.',
               'The chemical composition of a distant star.']
    emb = encoder.encode(fixture)
    similarity = emb @ emb.T
    if not similarity[0, 1] > similarity[0, 2]:
        raise ValueError('public semantic sanity check failed')
    if not np.allclose(np.linalg.norm(emb, axis=1), 1, atol=1e-5):
        raise ValueError('embedding norms failed')
    if not np.allclose(emb[0], encoder.encode([fixture[0]])[0], atol=1e-5):
        raise ValueError('embedding repeatability failed')
    reports = []
    for ds in R.INPUTS:
        base = R.OUT / 'public' / ds
        schema, chunks = R.read(base / 'schema.json'), R.read(base / 'chunks.json')
        q = R.read(base / 'retrieval_bootstrap.json')['queries']
        vectors = encoder.encode([c['text'] for c in chunks])
        query_vectors = encoder.encode([v['query'] for v in q])
        similarities = query_vectors @ vectors.T
        rankings, audit = [], []
        for i, query in enumerate(q):
            dense = sorted(range(len(chunks)), key=lambda j: (-float(similarities[i, j]), chunks[j]['chunk_id']))
            bm = [cid for cid, _ in R.bm25(query['query'], chunks)]
            fused = R.rrf([bm, [chunks[j]['chunk_id'] for j in dense]])
            rankings.append(fused)
            audit.append(dict(column=query['column'], query=query['query'], bm25=bm,
                              dense=[dict(chunk_id=chunks[j]['chunk_id'], cosine=float(similarities[i, j])) for j in dense], rrf=fused))
        order = R.rrf(rankings)[:8]
        selected = {c['chunk_id']: c for c in chunks}
        retrieved = [selected[c] for c in order]
        prompts = {}
        lengths = {}
        for condition, passages in [('RAG', retrieved), ('FULLDOC', chunks), ('SCHEMA', [])]:
            public = dict(public_schema=schema, retrieved_passages=passages)
            messages = [dict(role='system', content=R.SYSTEM), dict(role='user', content=json.dumps(public, ensure_ascii=False))]
            text, length = render_prompt(messages, R.OUT / 'runtime/models/qwen-tokenizer')
            # Input+output in the proposed context. No inference/truncation here.
            lengths[condition] = dict(input_tokens=length, max_model_len_proposed=8192,
                                      fits_with_2048_output=length + 2048 <= 8192,
                                      fits_with_4096_output=length + 4096 <= 8192)
            prompts[condition] = dict(messages=messages, rendered_text=text,
                response_format=dict(type='json_schema', json_schema=dict(name='relation_candidates', strict=True, schema=R.response_schema(schema))),
                executable=False, note='CPU preparation only. vLLM rendering parity, structured output and GPU fit unverified.')
        destination = R.OUT / 'hybrid' / ds
        R.write(destination / 'retrieval.json', dict(method='BM25 + official BGE-M3 ONNX dense CLS L2 + RRF(k=60)', queries=audit, selected_chunk_ids=order))
        R.write(destination / 'prompts.json', prompts)
        np.save(destination / 'chunk_embeddings.npy', vectors, allow_pickle=False)
        reports.append(dict(dataset=ds, corpus_chunks=len(chunks), retrieved_chunks=len(retrieved),
                            rag_full_same_evidence_set=set(order) == set(selected), token_lengths=lengths))
        print('CPU hybrid complete:', ds, lengths, flush=True)
    R.write(R.OUT / 'tests/hybrid_validation.json', dict(passed=True, checked_kst=R.now(),
          elapsed_seconds=time.monotonic() - started, providers=encoder.contract['providers'],
          graph_contract=encoder.contract, public_fixture_cosines=similarity.tolist(),
          datasets=reports, new_private_queries=0, llm_calls=0,
          limitations=['Semantic fixture sanity, not ONNX/PyTorch parity proof',
                       'Qwen chat template rendered locally; vLLM parity pending',
                       'Short official docs can make RAG and FULLDOC evidence identical',
                       'No candidate extraction / semantic review / DP generation yet']))
    packages = subprocess.check_output([str(R.ROOT / '.runtime/bootstrap/bin/uv'), 'pip', 'freeze',
                                       '--python', str(R.ROOT / '.runtime/envs/rag_exp169/bin/python')], text=True)
    R.write(R.OUT / 'runtime/requirements_lock.txt', packages)
    R.write(R.OUT / 'hybrid_manifest.json', dict(created_kst=R.now(),
          files={str(p.relative_to(R.ROOT)): R.sha(p) for p in (R.OUT / 'hybrid').rglob('*') if p.is_file()},
          source_sha256=R.sha(Path(__file__)), final_candidates_frozen=False))
    R.report()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['download', 'run'])
    mode = ap.parse_args().mode
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    if mode == 'download':
        download()
    else:
        run()
