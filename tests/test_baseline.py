import itertools
from pathlib import Path
import random
import tempfile
import unittest
from types import SimpleNamespace

import torch

from glossing.data import Example, build_vocab, read_examples
from glossing.model import GlossTagger, LinearChainCRF
from glossing.selection import Candidate, RandomSampling
from glossing.train import evaluate, load_checkpoint, run


class DataTests(unittest.TestCase):
    def parse(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'examples'
            path.write_text(text, encoding='utf-8')
            return read_examples(path)

    def test_alignment_normalization_and_lex(self):
        examples = self.parse('\\m o-lũ- a b c\n\\g CM-hear- DEF1PL ADDRESSIVE-PARTICLE PRES\n')
        self.assertEqual(examples[0].morphemes, ('o', 'lũ', 'a', 'b', 'c'))
        self.assertEqual(examples[0].labels, ('CM', 'LEX', 'DEF-1PL', 'ADDR', 'PRS'))

    def test_mismatch_is_error(self):
        for text in ['\\m a-b\n\\g CM\n', '\\m a-\n\\g CM-FOC\n', '\\m a\n']:
            with self.assertRaises(ValueError):
                self.parse(text)

    def test_vocab_uses_selected_examples(self):
        morphs, labels = build_vocab([Example('a', ('known',), ('CM',))])
        self.assertNotIn('dev-only', morphs)
        self.assertEqual(morphs['<UNK>'], 1)
        self.assertEqual(set(labels), {'CM', 'LEX'})

    def test_random_reproducible_without_replacement(self):
        pool = [Candidate(str(i), ('a',)) for i in range(20)]
        sampler = RandomSampling()
        a = sampler.select(pool, 10, rng=random.Random(42))
        self.assertEqual(a, sampler.select(pool, 10, rng=random.Random(42)))
        self.assertEqual(len(set(a)), 10)
        with self.assertRaises(ValueError):
            sampler.select(pool, 21, rng=random.Random(42))


class CRFTests(unittest.TestCase):
    def test_partition_decode_loss_and_padding_against_enumeration(self):
        torch.manual_seed(9)
        crf = LinearChainCRF(3).double()
        with torch.no_grad():
            for parameter in crf.parameters():
                parameter.copy_(torch.randn_like(parameter))
        emissions = torch.randn(2, 3, 3, dtype=torch.double, requires_grad=True)
        mask = torch.tensor([[True, True, True], [True, False, False]])
        tags = torch.tensor([[0, 2, 1], [2, 0, 0]])
        partitions, gold_scores, best_paths = [], [], []
        for b, length in enumerate([3, 1]):
            paths = list(itertools.product(range(3), repeat=length))
            def score(path):
                return crf.start[path[0]] + crf.end[path[-1]] + sum(emissions[b, t, label] for t, label in enumerate(path)) + sum(crf.transitions[a, z] for a, z in zip(path, path[1:]))
            scores = torch.stack([score(path) for path in paths])
            partitions.append(torch.logsumexp(scores, 0))
            gold_scores.append(score(tags[b, :length].tolist()))
            best_paths.append(list(paths[scores.argmax().item()]))
        torch.testing.assert_close(crf.log_partition(emissions, mask), torch.stack(partitions))
        self.assertEqual(crf.decode(emissions, mask), best_paths)
        loss = crf.neg_log_likelihood(emissions, tags, mask)
        torch.testing.assert_close(loss, (torch.stack(partitions) - torch.stack(gold_scores)).mean())
        loss.backward()
        self.assertTrue(torch.isfinite(emissions.grad).all())
        self.assertEqual(emissions.grad[1, 1:].abs().sum().item(), 0)

    def test_lstm_predictions_ignore_padding(self):
        torch.manual_seed(3)
        model = GlossTagger(10, 3, 4, 5).eval()
        single = model.predict(torch.tensor([[2]]), torch.tensor([[True]]))
        batch = model.predict(torch.tensor([[2, 0, 0], [3, 4, 5]]), torch.tensor([[True, False, False], [True, True, True]]))
        self.assertEqual(single[0], batch[0])

    def test_unseen_dev_labels_are_errors(self):
        model = GlossTagger(3, 1, 4, 5).eval()
        examples = [Example('dev', ('a', 'a'), ('UNSEEN', 'LEX'))]
        metrics, _ = evaluate(model, examples, {'<PAD>': 0, '<UNK>': 1, 'a': 2}, {'LEX': 0}, 2, 'cpu')
        self.assertEqual(metrics['accuracy'], 0.0)
        self.assertEqual(metrics['all_token_accuracy'], 0.5)
        self.assertEqual(metrics['unseen_label_tokens'], 1)
        self.assertEqual(metrics['grammatical_brier_score'], 2.0)
        self.assertEqual(metrics['grammatical_confidence_weighted_error'], 1.0)

    def test_two_rounds_checkpoint_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, dev = root / 'train', root / 'dev'
            train.write_text('\n\n'.join(f'\\m {"b" if i == 0 else f"a{i}"}-b\n\\g root-CM' for i in range(5)))
            dev.write_text('\\m a0-b\n\\g root-CM\n')
            args = SimpleNamespace(train=train, dev=dev, output=root / 'run1', initial_size=2,
                                   acquisition_size=1, rounds=2, epochs=2, batch_size=2,
                                   embedding_dim=4, hidden_size=5, threads=1, learning_rate=0.01,
                                   device='cpu', strategy='random', seed=42)
            report = run(args)
            first, second = report['rounds']
            self.assertEqual(second['selected_count'], 3)
            self.assertTrue(set(first['selected_ids']) < set(second['selected_ids']))
            self.assertFalse(set(first['acquired_ids']) & set(second['acquired_ids']))
            model, mv, lv = load_checkpoint(args.output / 'round_001/best.pt')
            checkpoint = torch.load(args.output / 'round_001/best.pt', weights_only=True)
            self.assertEqual(checkpoint['evaluation_ambiguous_morphemes'], ['b'])
            metrics, predictions = evaluate(model, read_examples(dev), mv, lv, 2, 'cpu',
                                            ambiguous_morphemes={'b'})
            self.assertEqual(predictions[0]['ambiguous'], [False, True])
            self.assertEqual(len(predictions[0]['confidence']), 2)
            self.assertIn('learning_curve_summary', report)
            for name in ('acquisition_metrics_selected_count.png', 'acquisition_metrics_selected_morphemes.png'):
                self.assertTrue((args.output / name).is_file())
            self.assertEqual(metrics, second['dev_metrics'])
            args.output = root / 'run2'
            repeated = run(args)
            self.assertEqual(report['rounds'], repeated['rounds'])


if __name__ == '__main__':
    unittest.main()
