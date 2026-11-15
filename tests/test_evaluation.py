"""Check post-training metrics against explicit counts and CRF enumeration."""
import itertools
import unittest

import torch

from glossing.evaluation import crf_token_marginals, macro_f1
from glossing.model import LinearChainCRF


class EvaluationTests(unittest.TestCase):
    def test_macro_f1_keeps_lexical_false_positives_and_unseen_classes(self):
        gold = ["LEX", "A", "A", "UNSEEN"]
        predicted = ["A", "A", "LEX", "LEX"]
        # A has one TP, one FP, and one FN; UNSEEN has no TP.
        self.assertAlmostEqual(macro_f1(gold, predicted, ["A", "UNSEEN"]), .25)
        self.assertAlmostEqual(macro_f1(gold, predicted, ["LEX", "A", "UNSEEN"]), 1 / 6)

    def test_marginals_match_enumeration_with_padding_and_single_token(self):
        crf = LinearChainCRF(2).double()
        with torch.no_grad():
            crf.start.copy_(torch.tensor([.3, -.2]))
            crf.end.copy_(torch.tensor([-.1, .4]))
            crf.transitions.copy_(torch.tensor([[.5, -.3], [.2, .7]]))
        emissions = torch.tensor([[[.2, -.4], [.7, .1], [-.3, .8]],
                                  [[.4, -.2], [99., -99.], [-99., 99.]]], dtype=torch.float64)
        mask = torch.tensor([[True, True, True], [True, False, False]])
        marginals = crf_token_marginals(crf, emissions, mask)
        for b, length in enumerate([3, 1]):
            paths = list(itertools.product(range(2), repeat=length))
            scores = []
            for path in paths:
                score = crf.start[path[0]] + crf.end[path[-1]]
                score = score + sum(emissions[b, t, label] for t, label in enumerate(path))
                score = score + sum(crf.transitions[path[t - 1], path[t]] for t in range(1, length))
                scores.append(score)
            probabilities = torch.stack(scores).softmax(0)
            expected = torch.zeros(length, 2, dtype=torch.float64)
            for path, probability in zip(paths, probabilities):
                for t, label in enumerate(path):
                    expected[t, label] += probability
            torch.testing.assert_close(marginals[b, :length], expected)
        torch.testing.assert_close(marginals.sum(-1), mask.double())
        self.assertEqual(marginals[1, 1:].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
