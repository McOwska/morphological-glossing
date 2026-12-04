import unittest

import numpy as np

from glossing.comparison_stats import holm_adjust, paired_prediction_test, paired_seed_test


class ComparisonStatsTests(unittest.TestCase):
    def predictions(self, n, correct=True, length=1):
        return [{"id": str(i), "gold": ["G"] * length,
                 "predicted": ["G" if correct else "LEX"] * length} for i in range(n)]

    def test_identical_predictions_give_zero_differences_and_unit_pvalues(self):
        a = self.predictions(3)
        for result in paired_prediction_test(a, a, bootstraps=30):
            self.assertEqual(result['Difference B-A'], 0)
            self.assertEqual(result['p raw'], 1)
            self.assertEqual(result['CI low'], 0)
            self.assertEqual(result['CI high'], 0)
            self.assertEqual(result['Null draws'], 8)

    def test_exact_known_effect_and_cluster_unit(self):
        # Six independent utterance wins: 2 extreme assignments out of 64.
        a, b = self.predictions(6, False), self.predictions(6)
        for result in paired_prediction_test(a, b, bootstraps=30):
            self.assertEqual(result['Difference B-A'], 1)
            self.assertEqual(result['p raw'], 2 / 64)
        # Thirty morphemes in one utterance still form one resampling unit.
        results = paired_prediction_test(self.predictions(1, False, 30), self.predictions(1, True, 30), bootstraps=30)
        for result in results:
            self.assertEqual(result['p raw'], 1)
            self.assertEqual(result['Utterances'], 1)

    def test_corpus_token_weighting_and_lexical_false_positives_in_f1(self):
        a = [{"id": "a", "gold": ["G"], "predicted": ["G"]},
             {"id": "b", "gold": ["LEX"] * 9, "predicted": ["G"] * 9}]
        b = [{"id": "a", "gold": ["G"], "predicted": ["G"]},
             {"id": "b", "gold": ["LEX"] * 9, "predicted": ["LEX"] * 9}]
        result = {r['metric']: r for r in paired_prediction_test(a, b, bootstraps=30)}
        self.assertAlmostEqual(result['all_token_accuracy']['A score'], .1)
        self.assertAlmostEqual(result['grammatical_macro_f1']['A score'], 2 / 11)
        self.assertAlmostEqual(result['accuracy']['Difference B-A'], 0)
        self.assertAlmostEqual(result['grammatical_macro_f1']['B score'], 1)

    def test_swap_symmetry_reproducibility_and_monte_carlo_correction(self):
        a, b = self.predictions(17, False), self.predictions(17)
        forward = paired_prediction_test(a, b, samples=99, bootstraps=30, seed=12)
        self.assertEqual(forward, paired_prediction_test(a, b, samples=99, bootstraps=30, seed=12))
        reverse = paired_prediction_test(b, a, samples=99, bootstraps=30, seed=12)
        for left, right in zip(forward, reverse):
            self.assertEqual(left['p raw'], .01)
            self.assertEqual(left['p raw'], right['p raw'])
            self.assertEqual(left['Difference B-A'], -right['Difference B-A'])

    def test_alignment_invalid_counts_and_no_grammatical_tokens(self):
        a, b = self.predictions(2), self.predictions(2)
        b[1]['id'] = 'other'
        with self.assertRaises(ValueError):
            paired_prediction_test(a, b)
        with self.assertRaises(ValueError):
            paired_prediction_test(a, a, bootstraps=0)
        lexical = [{"id": "a", "gold": ["LEX"], "predicted": ["LEX"]}]
        results = paired_prediction_test(lexical, lexical, bootstraps=30)
        self.assertTrue(np.isnan(results[0]['p raw']))
        self.assertTrue(np.isnan(results[2]['CI low']))

    def test_holm_known_values_nan_and_original_order(self):
        np.testing.assert_allclose(holm_adjust([.01, .04, .03, np.nan]), [.03, .06, .06, np.nan])
        np.testing.assert_allclose(holm_adjust([1, 1]), [1, 1])

    def test_seed_sign_flip_and_no_test_for_single_seed(self):
        result = paired_seed_test([.1] * 6, bootstraps=30)
        self.assertEqual(result['p raw'], 2 / 64)
        self.assertAlmostEqual(result['CI low'], .1)
        result = paired_seed_test([.1])
        self.assertTrue(np.isnan(result['p raw']))
        self.assertTrue(np.isnan(result['CI low']))
        self.assertEqual(paired_seed_test([0, 0], bootstraps=30)['p raw'], 1)


if __name__ == '__main__':
    unittest.main()
