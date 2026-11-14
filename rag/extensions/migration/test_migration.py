"""Unit tests for migration.py: retrieval primitives, migration orders, serving equality and
offline answer generation. No service clients are constructed.

    PYTHONPATH="$PWD/rag:$PWD" python -m unittest rag.extensions.migration.test_migration -v
"""
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from rag.extensions.migration.migration import (
    STRATEGIES, Partition, StrategySearch, bootstrap_difference, build_candidate, capture_usage,
    fit_map, merge, migration_mask, normalise, retrieve_ids, top,
)
from src.context_builder import SimpleContextBuilder


class MigrationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        self.a = normalise(rng.normal(size=(120, 12)))
        self.b = normalise(rng.normal(size=(120, 12)))
        self.qa, self.qb = self.a[7], self.b[7]

    def test_endpoints(self):
        for f, vectors, query in [(False, self.a, self.qa), (True, self.b, self.qb)]:
            p = Partition(self.a, self.b, np.full(120, f))
            np.testing.assert_array_equal(p.search(self.qa, self.qb), top(vectors @ query))

    def test_rrf_empty(self):
        for f, vectors, query in [(False, self.a, self.qa), (True, self.b, self.qb)]:
            p = Partition(self.a, self.b, np.full(120, f))
            np.testing.assert_array_equal(p.search(self.qa, self.qb, 'rrf'), top(vectors @ query))

    def test_orthogonal(self):
        w = fit_map(self.a, self.b)
        np.testing.assert_allclose(w.T @ w, np.eye(12), atol=1e-6)

    def test_procrustes_recovers_known_rotation(self):
        rotation, _ = np.linalg.qr(np.random.default_rng(9).normal(size=(12, 12)))
        target = self.a @ rotation
        w = fit_map(self.a, target)
        np.testing.assert_allclose(self.a @ w, target, atol=1e-6)

    def test_calibration_preserves_single_index_ranking(self):
        for f, vectors, query in [(False, self.a, self.qa), (True, self.b, self.qb)]:
            p = Partition(self.a, self.b, np.full(120, f))
            np.testing.assert_array_equal(p.search(self.qa, self.qb, 'zscore'), top(vectors @ query))

    def test_ridge_matches_direct_solution(self):
        w = fit_map(self.a, self.b, 'ridge', .1)
        np.testing.assert_allclose((self.a.T @ self.a + .1*np.eye(12)) @ w,
                                   self.a.T @ self.b, atol=1e-6)

    def test_overlapping_rrf_sums(self):
        ids = np.arange(3)
        ranks = merge(ids, np.array([3., 2., 1.]), ids, np.array([1., 2., 3.]), 3, 'rrf', 60)
        self.assertEqual(set(ranks), {0, 1, 2})
        self.assertEqual(ranks[-1], 1)

    def test_bootstrap_zero(self):
        self.assertEqual(bootstrap_difference([1, 0], [1, 0])['ci95'], [0., 0.])

    def test_ties(self):
        np.testing.assert_array_equal(top(np.ones(120)), np.arange(100))


class TailCalibrationTests(unittest.TestCase):
    def test_tailz_is_invariant_to_affine_score_scale(self):
        # A per-space affine transform of the scores (the cross-encoder scale mismatch)
        # must not change a tail-z merged ranking.
        rng = np.random.default_rng(3)
        sa, sb = rng.normal(size=400).astype(np.float32), rng.normal(size=600).astype(np.float32)
        ai, bi = np.arange(400), np.arange(400, 1000)
        base = merge(ai, sa, bi, sb, 1000, 'tailz', tail_frac=.05)
        shifted = merge(ai, sa, bi, 3 * sb + 7, 1000, 'tailz', tail_frac=.05)
        np.testing.assert_array_equal(base, shifted)


class MigrationOrderTests(unittest.TestCase):
    def test_default_matches_original_random_partition(self):
        a = np.zeros((120, 2))
        expected = np.zeros(120, bool)
        expected[np.random.default_rng(11).permutation(120)[:30]] = True
        np.testing.assert_array_equal(migration_mask(a, .25, 11), expected)

    def test_length_order_and_ties(self):
        a = np.zeros((4, 2))
        np.testing.assert_array_equal(migration_mask(a, .5, 11, 'length', [4, 1, 1, 3]),
                                      [False, True, True, False])

    def test_cluster_whole_nested_deterministic_endpoints(self):
        a = np.zeros((100, 2))
        labels = np.repeat(np.arange(20), 5)
        previous = np.zeros(100, bool)
        for f in (0, .1, .25, .5, .75, .9, 1):
            mask = migration_mask(a, f, 29, 'cluster', clusters=labels)
            np.testing.assert_array_equal(mask, migration_mask(a, f, 29, 'cluster', clusters=labels))
            self.assertTrue(np.all(~previous | mask))
            for c in range(20):
                self.assertEqual(len(np.unique(mask[labels == c])), 1)
            previous = mask
        self.assertTrue(previous.all())

    def test_strategy_uses_order(self):
        a = normalise(np.random.default_rng(1).normal(size=(20, 4)))
        s = StrategySearch(a, a, 'tailz_mix', .5, 11, {}, order='length', lengths=np.arange(20)[::-1])
        np.testing.assert_array_equal(s.partition.bi, np.arange(10, 20))

    def test_bad_order_inputs(self):
        for order in ('bad', 'length', 'cluster'):
            with self.assertRaises(ValueError):
                migration_mask(np.zeros((10, 2)), .5, 11, order)

    def test_cluster_chooses_nearest_whole_prefix(self):
        a = np.zeros((10, 2))
        labels = np.array([0] * 3 + [1] * 7)
        for seed in (11, 29, 47):
            traversal = np.random.default_rng(seed).permutation([0, 1])
            first_size = np.sum(labels == traversal[0])
            candidates = [0, first_size, 10]
            for f in (0, .1, .25, .5, .75, .9, 1):
                mask = migration_mask(a, f, seed, 'cluster', clusters=labels)
                self.assertEqual(mask.sum(), candidates[np.argmin(np.abs(np.array(candidates)-10*f))])

    def test_order_cli_acceptance(self):
        script = Path(__file__).with_name('migration.py')
        help_run = subprocess.run([sys.executable, str(script), 'run', '--help'], capture_output=True, text=True)
        self.assertEqual(help_run.returncode, 0)
        self.assertIn('--order {random,length,cluster}', help_run.stdout)
        invalid = subprocess.run([sys.executable, str(script), 'run', '--out', 'unused', '--order', 'invalid'],
                                 capture_output=True, text=True)
        self.assertEqual(invalid.returncode, 2)
        self.assertIn('invalid choice', invalid.stderr)

    def test_unknown_command_lists_commands(self):
        script = Path(__file__).with_name('migration.py')
        listing = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
        self.assertEqual(listing.returncode, 2)
        for command in ('run', 'answers', 'summarise-answers', 'analyse', 'validate', 'plot',
                        'plot-mechanisms', 'demo', 'fingerprint'):
            self.assertIn(command, listing.stderr)


class StrategyAnswersTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        self.a = normalise(rng.normal(size=(120, 12)))
        self.b = normalise(rng.normal(size=(120, 12)))
        self.qa, self.qb = self.a[7], self.b[7]
        self.ids = [f'doc-{i}' for i in range(120)]
        self.tuning = dict(map_method='ridge', ridge_lambda=.01,
                           mapped_merge='zscore', rrf_k=60, calibration_top_n=100)

    def test_matches_original_harness_rankings(self):
        # Independent reference preserves the harness formula before factoring.
        for seed in (11, 29):
            for f in (0., .5, 1.):
                mask = np.zeros(len(self.a), dtype=bool)
                mask[np.random.default_rng(seed).permutation(len(self.a))[:round(f*len(self.a))]] = True
                partition = Partition(self.a, self.b, mask)
                w = fit_map(self.a[mask], self.b[mask], 'ridge', .01) if mask.any() else None
                all_ids = np.arange(len(self.a))
                expected = {
                    'old_only': top(self.a @ normalise(self.qa)),
                    'new_only': top(self.b @ normalise(self.qb)),
                    'naive_mix': partition.search(self.qa, self.qb, 'raw', 60, 100),
                    'calibrated_mix': partition.search(self.qa, self.qb, 'zscore', 60, 100),
                    'tailz_mix': partition.search(self.qa, self.qb, 'tailz', 60, 100, .02),
                    'rrf_dual': partition.search(self.qa, self.qb, 'rrf', 60, 100),
                    'mapped_query': partition.search(self.qa,
                        normalise(self.qa @ w) if w is not None else self.qa, 'zscore', 60, 100),
                    'dual_full': merge(all_ids, self.a @ normalise(self.qa), all_ids,
                        self.b @ normalise(self.qb), len(self.a), 'rrf', 60, 100),
                }
                for strategy in STRATEGIES:
                    with self.subTest(strategy=strategy, f=f, seed=seed):
                        serving = StrategySearch(self.a, self.b, strategy, f, seed, self.tuning)
                        np.testing.assert_array_equal(serving.search(self.qa, self.qb), expected[strategy])
                        vectors = {'enc_a': self.qa, 'enc_b': self.qb}
                        self.assertEqual(retrieve_ids(serving, self.ids, vectors, 5),
                                         [self.ids[i] for i in expected[strategy][:5]])

    def test_offline_candidate_uses_only_needed_encoder_and_baseline_prompt(self):
        for strategy in STRATEGIES:
            serving = StrategySearch(self.a, self.b, strategy, .5, 11, self.tuning)
            encoders = {'enc_a': Mock(), 'enc_b': Mock()}
            encoders['enc_a'].encode.return_value = self.qa
            encoders['enc_b'].encode.return_value = self.qb
            data = SimpleNamespace(record_text=lambda rid: 'Evidence for ' + rid)
            builder = Mock(wraps=SimpleContextBuilder())
            row = build_candidate({'query_id': 'q1'},
                {'transcript': 'A question?', 'asr_ms': 17.5}, 'practice', serving,
                self.ids, encoders, data, builder, 5)
            self.assertEqual(row['answer'], '')
            self.assertEqual(row['timing']['asr_ms'], 17.5)
            self.assertEqual(row['timing']['generation_ms'], 0.)
            self.assertEqual(set(row['timing']['embedding_ms']), set(serving.encoders))
            for name in encoders:
                self.assertEqual(encoders[name].encode.call_count, int(name in serving.encoders))
            prompt = SimpleContextBuilder().build('A question?', row['retrieved_record_ids'], data)['prompt']
            self.assertEqual(row['timing']['prompt_chars'], len(prompt))
            self.assertEqual(row['timing']['prompt_words'], len(prompt.split()))
            self.assertEqual(row['timing']['context_record_ids'], row['retrieved_record_ids'])

    def test_usage_capture_preserves_request_and_clears_missing_usage(self):
        create = Mock(side_effect=[SimpleNamespace(usage=SimpleNamespace(
            prompt_tokens=40, completion_tokens=12)), SimpleNamespace(usage=None)])
        generator = SimpleNamespace(client=SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=create))))
        usage = capture_usage(generator)
        generator.client.chat.completions.create(model='baseline', temperature=.1)
        self.assertEqual(usage, {'prompt_tokens': 40, 'completion_tokens': 12})
        create.assert_called_once_with(model='baseline', temperature=.1)
        generator.client.chat.completions.create(model='baseline')
        self.assertEqual(usage, {})

    def test_invalid_fraction(self):
        for f in (-.1, 1.1, float('nan')):
            with self.assertRaises(ValueError):
                StrategySearch(self.a, self.b, 'rrf_dual', f, 11, self.tuning)


if __name__ == '__main__':
    unittest.main()
