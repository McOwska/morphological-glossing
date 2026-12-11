from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from glossing.model import LinearChainCRF
from glossing.selection import (
    Candidate, DiversitySampling, EntropySampling,
    LinearContextualMorphologyCoverageSampling, MorphologyCoverageSampling,
    RandomSampling, STRATEGIES, WeightedContextualMorphologyCoverageSampling,
)
from glossing.train import run


class FixedTagger(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.crf = LinearChainCRF(2)

    def forward(self, x, mask):
        # Known token 2 has confident emissions; all other inputs are uncertain.
        return torch.stack(((x == 2).float() * 10, torch.zeros_like(x).float()), -1)


class SelectionTests(unittest.TestCase):
    def test_linear_contextual_uses_raw_counts_and_full_length(self):
        sampler = LinearContextualMorphologyCoverageSampling(max_ngram=1)
        self.assertEqual(sampler._feature_score((1, ('common',)), 4, 1), 2.0)
        pool = [
            Candidate('repeated', ('common', 'common')),
            Candidate('short', ('rare',)),
            Candidate('mixed', ('common', 'covered')),
        ]
        selected = (Candidate('seed', ('common', 'covered')),)
        chosen = sampler.select(pool, 1, rng=random.Random(4), selected=selected)
        self.assertEqual(chosen, ['short'])

    def test_weighted_contextual_discounts_long_and_singleton_features(self):
        sampler = WeightedContextualMorphologyCoverageSampling()
        self.assertEqual(sampler._feature_weight((1, ('a',)), 2), 1.0)
        self.assertEqual(sampler._feature_weight((2, ('a', 'b')), 2), 0.5)
        self.assertEqual(sampler._feature_weight((3, ('a', 'b', 'c')), 2), 0.25)
        self.assertEqual(sampler._feature_weight((3, ('a', 'b', 'c')), 1), 0.0625)
        pool = [Candidate('rare', ('rare',)), Candidate('shared1', ('shared',)),
                Candidate('shared2', ('shared',))]
        chosen = sampler.select(pool, 1, rng=random.Random(4),
                                selected=(Candidate('seed', ('old',)),))
        self.assertIn(chosen[0], {'shared1', 'shared2'})

    def test_shared_random_start_validation_and_reproducibility(self):
        pool = [Candidate(str(i), (f'm{i}',)) for i in range(8)]
        initial = RandomSampling().select(pool, 3, rng=random.Random(12))
        for name, strategy in STRATEGIES.items():
            with self.subTest(strategy=name):
                sampler = strategy()
                self.assertEqual(sampler.select(pool, 3, rng=random.Random(12)), initial)
                self.assertEqual(sampler.select([], 0, rng=random.Random(12)), [])
                for size in (-1, 9):
                    with self.assertRaises(ValueError):
                        sampler.select(pool, size, rng=random.Random(12))
                kwargs = dict(selected=(Candidate('annotated', ('m0',)),),
                              model=FixedTagger(), morpheme_vocab={'<UNK>': 1, 'm0': 2})
                chosen = sampler.select(pool, 5, rng=random.Random(7), **kwargs)
                self.assertEqual(chosen, sampler.select(pool, 5, rng=random.Random(7), **kwargs))
                self.assertEqual(len(set(chosen)), 5)
                self.assertTrue(set(chosen) <= {ex.id for ex in pool})

    def test_entropy_averages_tokens_handles_unknowns_and_restores_mode(self):
        pool = [Candidate('confident-long', ('known',) * 8),
                Candidate('mixed', ('known', 'unknown')),
                Candidate('uncertain', ('unknown',))]
        model = FixedTagger().train()
        kwargs = dict(model=model, morpheme_vocab={'<UNK>': 1, 'known': 2},
                      selected=(Candidate('seed', ('known',)),))
        acquired = EntropySampling().select(pool, 3, rng=random.Random(1), **kwargs)
        self.assertEqual(acquired, ['uncertain', 'mixed', 'confident-long'])
        self.assertTrue(model.training)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        model.eval()
        EntropySampling().select(pool, 1, rng=random.Random(1), **kwargs)
        self.assertFalse(model.training)

    def test_entropy_uses_crf_transitions_not_emission_softmax(self):
        model = FixedTagger()
        with torch.no_grad():
            model.crf.start.copy_(torch.tensor([0., 100.]))
            model.crf.transitions.copy_(torch.tensor([[0., 0.], [0., 100.]]))
        # Strong transition preferences make the long utterance more confident,
        # despite both utterances having identical zero emission logits.
        pool = [Candidate('long', ('unknown',) * 4), Candidate('short', ('unknown',))]
        chosen = EntropySampling().select(
            pool, 1, rng=random.Random(1), model=model, morpheme_vocab={'<UNK>': 1},
            selected=(Candidate('seed', ('known',)),))
        self.assertEqual(chosen, ['short'])

    def test_entropy_batches_and_requires_model_after_seed(self):
        pool = [Candidate(str(i), ('unknown',)) for i in range(67)]
        selected = (Candidate('seed', ('known',)),)
        with self.assertRaises(ValueError):
            EntropySampling().select(pool, 1, rng=random.Random(1), selected=selected)
        acquired = EntropySampling().select(
            pool, 67, rng=random.Random(1), selected=selected,
            model=FixedTagger(), morpheme_vocab={'<UNK>': 1})
        self.assertEqual(set(acquired), {ex.id for ex in pool})

    def test_diversity_avoids_annotated_and_batch_duplicates(self):
        pool = [Candidate('same', ('aaa',)), Candidate('novel1', ('zzz',)),
                Candidate('novel2', ('zzz',)), Candidate('other', ('bbb',))]
        acquired = DiversitySampling().select(
            pool, 2, rng=random.Random(4), selected=(Candidate('seed', ('aaa',)),))
        self.assertNotIn('same', acquired)
        self.assertIn('other', acquired)
        self.assertEqual(len(set(acquired) & {'novel1', 'novel2'}), 1)

    def test_morphology_prefers_useful_uncovered_forms_and_updates_batch(self):
        pool = [Candidate('covered', ('old',)), Candidate('useful1', ('new',)),
                Candidate('useful2', ('new',)), Candidate('singleton', ('rare',))]
        acquired = MorphologyCoverageSampling().select(
            pool, 2, rng=random.Random(4), selected=(Candidate('seed', ('old',) * 10),))
        self.assertIn(acquired[0], {'useful1', 'useful2'})
        self.assertEqual(acquired[1], 'singleton')

    def test_morphology_counts_each_type_once_in_utterance_score(self):
        pool = [Candidate('single', ('new',)), Candidate('repeated', ('new',) * 30)]
        selected = (Candidate('seed', ('old',)),)
        # Both candidates must tie despite different token counts.
        for seed in range(5):
            expected = list(pool)
            random.Random(seed).shuffle(expected)
            acquired = MorphologyCoverageSampling().select(
                pool, 1, rng=random.Random(seed), selected=selected)
            self.assertEqual(acquired, [expected[0].id])

    def test_all_strategies_complete_two_training_rounds_with_same_seed_set(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, dev = root / 'train', root / 'dev'
            train.write_text('\n\n'.join(f'\\m a{i}-b\n\\g root-CM' for i in range(6)))
            dev.write_text('\\m a0-b\n\\g root-CM\n')
            initial = None
            for name in STRATEGIES:
                args = SimpleNamespace(
                    train=train, dev=dev, output=root / name, initial_size=2,
                    acquisition_size=2, rounds=2, epochs=1, batch_size=2,
                    embedding_dim=4, hidden_size=5, threads=1, learning_rate=0.01,
                    device='cpu', strategy=name, seed=42)
                with patch('glossing.train.save_training_plot'), patch('glossing.train.save_experiment_plots'):
                    report = run(args)
                first, second = report['rounds']
                if initial is None:
                    initial = first['acquired_ids']
                self.assertEqual(first['acquired_ids'], initial)
                self.assertEqual(second['selected_count'], 4)
                self.assertFalse(set(first['acquired_ids']) & set(second['acquired_ids']))
                self.assertTrue((args.output / 'round_001' / 'best.pt').is_file())


if __name__ == '__main__':
    unittest.main()
