import itertools
import unittest

import torch

from glossing.data import Example
from glossing.metrics import ambiguous_forms, learning_curve_summary, summarize_predictions
from glossing.model import LinearChainCRF


class MarginalTests(unittest.TestCase):
    def test_posteriors_match_exhaustive_paths_and_ignore_padding(self):
        torch.manual_seed(15)
        crf = LinearChainCRF(3).double()
        with torch.no_grad():
            for parameter in crf.parameters():
                parameter.copy_(torch.randn_like(parameter))
        emissions = torch.randn(3, 4, 3, dtype=torch.double)
        mask = torch.tensor([[True] * 4, [True, True, False, False], [True, False, False, False]])
        actual = crf.marginals(emissions, mask)
        for b, length in enumerate([4, 2, 1]):
            paths = list(itertools.product(range(3), repeat=length))
            scores = torch.stack([
                crf.start[path[0]] + crf.end[path[-1]]
                + sum(emissions[b, t, tag] for t, tag in enumerate(path))
                + sum(crf.transitions[a, z] for a, z in zip(path, path[1:]))
                for path in paths
            ])
            posterior = scores.softmax(0)
            expected = torch.zeros(length, 3, dtype=torch.double)
            for path, probability in zip(paths, posterior):
                for t, tag in enumerate(path):
                    expected[t, tag] += probability
            torch.testing.assert_close(actual[b, :length], expected)
            self.assertEqual(actual[b, length:].abs().sum().item(), 0)
        extreme = emissions * 10000
        result = crf.marginals(extreme, mask)
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(result.sum(2)[mask], torch.ones(7, dtype=torch.double))


class MetricTests(unittest.TestCase):
    def predictions(self):
        # A false grammatical prediction on LEX must count against grammatical precision.
        return [{"gold": ["A", "A", "B", "LEX"], "predicted": ["A", "LEX", "A", "A"],
                 "confidence": [0.9, 0.6, 0.8, 0.7], "brier": [0.02, 0.72, 1.28, 0.98],
                 "ambiguous": [True, False, True, False]}]

    def test_macro_f1_counts_lex_false_positives_and_unseen_labels(self):
        result = summarize_predictions(self.predictions(), {"A": 0, "LEX": 1})
        self.assertEqual(result["accuracy"], 1 / 3)
        self.assertEqual(result["all_token_accuracy"], 1 / 4)
        self.assertEqual(result["grammatical_macro_f1"], 0.2)  # A F1=.4; unseen B F1=0
        self.assertEqual(result["per_label"]["A"]["precision"], 1 / 3)
        self.assertEqual(result["unseen_label_tokens"], 1)
        self.assertEqual(result["ambiguous_accuracy"], 0.5)
        self.assertEqual(result["ambiguous_grammatical_tokens"], 2)
        self.assertAlmostEqual(result["confidence_weighted_error"], 0.525)
        self.assertAlmostEqual(result["brier_score"], 0.75)

    def test_confident_errors_cost_more_and_empty_subsets_are_null(self):
        low = self.predictions()
        high = self.predictions()
        high[0]["confidence"][1] = 0.99
        a = summarize_predictions(low, {})
        b = summarize_predictions(high, {})
        self.assertGreater(b["confidence_weighted_error"], a["confidence_weighted_error"])
        for row in high:
            row["ambiguous"] = [False] * len(row["gold"])
        self.assertIsNone(summarize_predictions(high, {})["ambiguous_accuracy"])
        self.assertIsNone(summarize_predictions([], {})["accuracy"])

    def test_ambiguity_uses_reference_normalized_labels(self):
        examples = [Example("1", ("x", "y"), ("A", "LEX")),
                    Example("2", ("x", "y"), ("B", "LEX"))]
        self.assertEqual(ambiguous_forms(examples), {"x"})

    def test_aulc_nonuniform_budgets_single_round_and_missing_values(self):
        rounds = [{"selected_count": x, "selected_morphemes": m,
                   "dev_metrics": {"accuracy": y, "confidence_weighted_error": 1 - y}}
                  for x, m, y in [(10, 30, 0.2), (20, 90, 0.6), (50, 120, 0.8)]]
        summary = learning_curve_summary(rounds)
        score = summary["selected_count"]["metrics"]["accuracy"]
        self.assertAlmostEqual(score["area"], 25)
        self.assertAlmostEqual(score["normalized_area"], 0.625)
        self.assertAlmostEqual(summary["selected_morphemes"]["metrics"]["accuracy"]["area"], 45)
        self.assertFalse(summary["selected_count"]["metrics"]["confidence_weighted_error"]["higher_is_better"])
        self.assertIsNone(summary["selected_count"]["metrics"]["ambiguous_accuracy"]["area"])
        self.assertIsNone(learning_curve_summary(rounds[:1])["selected_count"]["metrics"]["accuracy"]["area"])
        rounds[1]["dev_metrics"]["accuracy"] = None
        self.assertIsNone(learning_curve_summary(rounds)["selected_count"]["metrics"]["accuracy"]["area"])
        with self.assertRaises(ValueError):
            learning_curve_summary([rounds[0], rounds[0]])


if __name__ == "__main__":
    unittest.main()
