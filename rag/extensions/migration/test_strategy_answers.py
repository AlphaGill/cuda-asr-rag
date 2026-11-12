"""Serving equality and offline generation tests. No service clients are constructed."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from rag.extensions.migration.core import (
    STRATEGIES, Partition, StrategySearch, fit_map, merge, normalise, top,
)
from rag.extensions.migration.generate_strategy_answers import (
    build_candidate, capture_usage, retrieve_ids,
)
from src.context_builder import SimpleContextBuilder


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
