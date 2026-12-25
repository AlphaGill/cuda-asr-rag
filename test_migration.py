import unittest
import numpy as np

from migration import (
    Partition, StrategySearch, bootstrap_difference, merge, migration_mask, normalise, top,
)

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

    def test_calibration_preserves_single_index_ranking(self):
        for f, vectors, query in [(False, self.a, self.qa), (True, self.b, self.qb)]:
            p = Partition(self.a, self.b, np.full(120, f))
            np.testing.assert_array_equal(p.search(self.qa, self.qb, 'zscore'), top(vectors @ query))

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
