"""Public fixtures and adversarial acceptance tests for EXP169. No DP queries."""
import copy
import json
import re
from pathlib import Path
import tempfile
import unittest

import exp169_public_rag as R


class CandidateBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.schema = dict(dataset='fixture', target='outcome',
                           columns=[dict(name=c, type='float') for c in ('visits', 'time', 'age', 'outcome')])
        self.chunks = [dict(dataset='fixture', chunk_id='definitions:0',
                            text='visits is a count of page visits. time is time spent on those pages.')]
        self.work = [('visits', 'time'), ('visits', 'age')]
        self.obj = dict(dataset='fixture', candidates=[dict(columns=['visits', 'time'],
                        relation_type='M', reason='Count and duration of the same activity.',
                        support_kind='inference', rank=1,
                        evidence=[dict(chunk_id='definitions:0', quote='time is time spent on those pages.')])])

    def check(self, obj=None, chunks=None):
        return R.validate_response(self.obj if obj is None else obj, self.schema,
                                   self.chunks if chunks is None else chunks, self.work)

    def rejected(self, mutate):
        obj = copy.deepcopy(self.obj)
        mutate(obj)
        with self.assertRaises((ValueError, TypeError)):
            self.check(obj)

    def test_valid_location_does_not_approve_semantics(self):
        result = self.check()
        self.assertTrue(result['structure_passed'])
        self.assertFalse(result['semantic_review_passed'])
        self.assertFalse(result['approved_for_private_use'])

    def test_zero_candidates(self):
        self.assertEqual(self.check(dict(dataset='fixture', candidates=[]))['candidates'], [])

    def test_bad_columns(self):
        for pair in [['visits', 'hallucinated'], ['visits', 'visits'], ['visits', 'time', 'age'],
                     ['visits', 'outcome'], ['time', 'age'], 'visits,time']:
            with self.subTest(pair=pair):
                self.rejected(lambda o: o['candidates'][0].update(columns=pair))

    def test_reversed_duplicate(self):
        def mutate(o):
            q = copy.deepcopy(o['candidates'][0]); q.update(columns=['time', 'visits'], rank=2)
            o['candidates'].append(q)
        self.rejected(mutate)

    def test_wrong_dataset(self):
        self.rejected(lambda o: o.update(dataset='another'))

    def test_quote_and_supplied_evidence_boundary(self):
        for evidence in [[], [dict(chunk_id='unretrieved', quote='time')],
                         [dict(chunk_id='definitions:0', quote='fabricated constraint')],
                         [dict(chunk_id='definitions:0', quote=' ')]]:
            with self.subTest(evidence=evidence):
                self.rejected(lambda o: o['candidates'][0].update(evidence=evidence))

    def test_foreign_passage(self):
        chunks = copy.deepcopy(self.chunks); chunks[0]['dataset'] = 'other'
        with self.assertRaises(ValueError): self.check(chunks=chunks)

    def test_duplicate_passage(self):
        with self.assertRaises(ValueError): self.check(chunks=self.chunks * 2)

    def test_strict_rank(self):
        for rank in [True, 0, 2, 1.0, '1']:
            with self.subTest(rank=rank):
                self.rejected(lambda o: o['candidates'][0].update(rank=rank))

    def test_unknown_fields(self):
        self.rejected(lambda o: o.update(private_rows=[]))
        self.rejected(lambda o: o['candidates'][0].update(correlation=.9))

    def test_bad_relation(self):
        self.rejected(lambda o: o['candidates'][0].update(relation_type='causal'))
        self.rejected(lambda o: o['candidates'][0].update(support_kind='statistically_proven'))

    def test_no_automatic_semantic_approval_for_unrelated_quote(self):
        # Exact substring checks do not demonstrate that evidence supports a pair.
        self.obj['candidates'][0]['evidence'][0]['quote'] = 'visits'
        self.assertFalse(self.check()['approved_for_private_use'])


class RetrievalTests(unittest.TestCase):
    def test_identifiers_and_deterministic_ties(self):
        chunks = [dict(chunk_id='b', text='Administrative_Duration measured time'),
                  dict(chunk_id='a', text='Administrative_Duration measured time'),
                  dict(chunk_id='c', text='A different variable')]
        self.assertEqual([c for c, _ in R.bm25('Administrative_Duration', chunks)], ['a', 'b', 'c'])
        self.assertGreater(R.bm25('Duration', chunks)[0][1], 0)

    def test_rrf_ranks_not_raw_score_magnitudes(self):
        self.assertEqual(R.rrf([['a', 'b'], ['b', 'a']]), ['a', 'b'])
        with self.assertRaises(ValueError): R.rrf([['a', 'a']])

    def test_empty_corpus(self):
        self.assertEqual(R.bm25('anything', []), [])

    def test_exact_offsets_long_lines_unicode(self):
        text = ('한글 변수 설명\n' * 1000) + ('x' * 5000)
        chunks = R.make_chunks('fixture', 'doc', text)
        self.assertEqual(''.join(c['text'] for c in chunks), text)
        for c in chunks:
            self.assertEqual(text[c['char_start']:c['char_end']], c['text'])
            self.assertLessEqual(len(c['text']), 2400)

    def test_private_path_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root / 'train.csv').write_text('secret')
            reader = R.PublicReader([root / 'schema.json'])
            with self.assertRaises(PermissionError): reader.load(root / 'train.csv')
            self.assertEqual(reader.audit, [])


class ActualPublicInputTests(unittest.TestCase):
    def test_seven_dataset_provenance(self):
        m = R.verify()
        self.assertEqual(len(m['datasets']), 7)
        self.assertFalse(m['private_records_read'])
        self.assertFalse(m['llm_inference_executed'])
        for ds in R.INPUTS:
            base = R.OUT / 'public' / ds
            schema = R.read(base / 'schema.json')
            pairs = R.read(base / 'eligible_pairs.json')
            self.assertTrue(pairs)
            self.assertTrue(all(schema['target'] not in p for p in pairs))
            self.assertTrue(R.read(base / 'chunks.json'))
            self.assertTrue(list(base.glob('prompt_preview_*.json')))
            for p in base.glob('prompt_preview_*.json'):
                self.assertFalse(R.read(p)['executable'])
        audit = R.read(R.OUT / 'public_read_audit.json')
        self.assertTrue(all(not a['path'].endswith(('.csv', '.gz', '.npz')) for a in audit))

    def test_bank_version_and_default_aliases(self):
        chunks = R.read(R.OUT / 'public/bank_marketing/chunks.json')
        self.assertEqual({c['doc_id'] for c in chunks}, {'bank_names'})
        self.assertIn('-1 means client was not previously contacted', ''.join(c['text'] for c in chunks))
        s = R.read(R.OUT / 'public/default_credit/schema.json')
        aliases = {c['name']: c.get('official_alias') for c in s['columns']}
        self.assertEqual(aliases['PAY_0'], 'X6')
        self.assertEqual(aliases['PAY_2'], 'X7')
        self.assertEqual(aliases['PAY_AMT6'], 'X23')

    def test_acs_variable_blocks_not_split(self):
        chunks = R.read(R.OUT / 'public/acs_mobility_ca/chunks.json')
        text = ''.join(c['text'] for c in chunks)
        heads = list(re.finditer(r'^[A-Z][A-Z0-9]*\s+(?:Character|Numeric)\s+\d+\s*$', text, re.M))
        self.assertEqual(len(heads), 21)  # 20 predictors plus original target MIG
        for i, head in enumerate(heads):
            end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
            # Ignore only separator whitespace between definition blocks.
            body_end = head.start() + len(text[head.start():end].rstrip())
            self.assertTrue(any(c['char_start'] <= head.start() and c['char_end'] >= body_end for c in chunks), head.group())


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    R.write(R.OUT / 'tests/public_validation.json', dict(
        checked_kst=R.now(), passed=result.wasSuccessful(), tests_run=result.testsRun,
        errors=len(result.errors), failures=len(result.failures), private_queries=0,
        source_sha256={str(Path(p).relative_to(R.ROOT)): R.sha(p) for p in [__file__, R.__file__]},
        limitations=['No real LLM/hybrid test yet', 'Exact evidence text is not semantic/statistical verification']))
    R.report()
    raise SystemExit(0 if result.wasSuccessful() else 1)
