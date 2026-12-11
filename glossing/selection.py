"""Acquire whole utterances using morphemes, never the pool's gold labels.

All strategies use random sampling until an initial annotated set is available.
``selected`` contains only the morpheme sequences of previously acquired examples.
"""
from collections import Counter
from dataclasses import dataclass
from functools import partial
import math
import random
from typing import Protocol

import torch

from .evaluation import crf_token_marginals


@dataclass(frozen=True)
class Candidate:
    id: str
    morphemes: tuple[str, ...]


class SelectionStrategy(Protocol):
    def select(self, pool: list[Candidate], size: int, *, rng: random.Random,
               model=None, morpheme_vocab=None, label_vocab=None,
               selected: tuple[Candidate, ...] = ()) -> list[str]: ...


def _validate(pool, size):
    if size < 0 or size > len(pool):
        raise ValueError("Sample size must be between zero and the remaining pool size")


class RandomSampling:
    def select(self, pool, size, *, rng, model=None, morpheme_vocab=None,
               label_vocab=None, selected=()):
        _validate(pool, size)
        return [candidate.id for candidate in rng.sample(pool, size)]


class EntropySampling:

    @torch.no_grad()
    def select(self, pool, size, *, rng, model=None, morpheme_vocab=None,
               label_vocab=None, selected=()):
        _validate(pool, size)
        if not size:
            return []
        if not selected:
            return RandomSampling().select(pool, size, rng=rng)
        if model is None or morpheme_vocab is None:
            raise ValueError("Entropy sampling requires a trained model and morpheme vocabulary")
        device = next(model.parameters()).device
        # Shuffle first so equal scores are resolved reproducibly by the RNG.
        order = list(pool)
        rng.shuffle(order)
        scored = []
        was_training = model.training
        model.eval()
        try:
            for offset in range(0, len(order), 64):
                batch = order[offset:offset + 64]
                lengths = torch.tensor([len(ex.morphemes) for ex in batch], device=device)
                if (lengths == 0).any():
                    raise ValueError("Entropy sampling requires nonempty utterances")
                x = torch.full((len(batch), int(lengths.max().item())),
                               morpheme_vocab.get("<PAD>", 0), dtype=torch.long, device=device)
                for i, ex in enumerate(batch):
                    x[i, :len(ex.morphemes)] = torch.tensor(
                        [morpheme_vocab.get(m, morpheme_vocab.get("<UNK>", 1))
                         for m in ex.morphemes], device=device)
                mask = torch.arange(x.size(1), device=device)[None, :] < lengths[:, None]
                probabilities = crf_token_marginals(model.crf, model(x, mask), mask)
                entropy = -torch.special.xlogy(probabilities, probabilities).sum(-1)
                scores = (entropy * mask).sum(1) / lengths
                scored.extend(zip(batch, scores.cpu().tolist()))
        finally:
            model.train(was_training)
        scored.sort(key=lambda item: item[1], reverse=True)
        return [ex.id for ex, _ in scored[:size]]


def _features(candidate):
    features = Counter()
    for morph in candidate.morphemes:
        features[("morpheme", morph)] += 1
        bounded = f"^{morph}$"
        for n in range(2, 5):
            for start in range(len(bounded) - n + 1):
                features[("character", bounded[start:start + n])] += 1
    return features


def _tfidf(candidates):
    # Fit to annotated inputs plus remaining pool inputs; no labels are used.
    counts = [_features(ex) for ex in candidates]
    df = Counter(feature for row in counts for feature in row)
    vectors = []
    for row in counts:
        vector = {f: (1 + math.log(count)) * (1 + math.log((1 + len(counts)) / (1 + df[f])))
                  for f, count in row.items()}
        norm = math.sqrt(sum(value * value for value in vector.values()))
        vectors.append({f: value / norm for f, value in vector.items()} if norm else {})
    return vectors


def _cosine_distance(a, b):
    if not a and not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return max(0.0, 1.0 - sum(value * b.get(f, 0.0) for f, value in a.items()))


class DiversitySampling:

    def select(self, pool, size, *, rng, model=None, morpheme_vocab=None,
               label_vocab=None, selected=()):
        _validate(pool, size)
        if not size:
            return []
        if not selected:
            return RandomSampling().select(pool, size, rng=rng)
        order = list(pool)
        rng.shuffle(order)
        vectors = _tfidf(order + list(selected))
        distances = [min(_cosine_distance(vector, center) for center in vectors[len(order):])
                     for vector in vectors[:len(order)]]
        acquired = []
        for _ in range(size):
            index = max(range(len(order)), key=distances.__getitem__)
            acquired.append(order[index].id)
            distances[index] = -1.0
            for j in range(len(order)):
                if distances[j] >= 0:
                    distances[j] = min(distances[j], _cosine_distance(vectors[j], vectors[index]))
        return acquired


class MorphologyCoverageSampling:

    def select(self, pool, size, *, rng, model=None, morpheme_vocab=None,
               label_vocab=None, selected=()):
        _validate(pool, size)
        if not size:
            return []
        if not selected:
            return RandomSampling().select(pool, size, rng=rng)
        counts = Counter(m for ex in selected for m in ex.morphemes)
        df = Counter(m for ex in pool for m in set(ex.morphemes))
        remaining = list(pool)
        rng.shuffle(remaining)

        def score(ex):
            types = set(ex.morphemes)
            gain = sum(
                math.log1p(df[m]) / (1 + counts[m])
                for m in sorted(types)
            )
            return gain / math.sqrt(max(1, len(types)))

        acquired = []
        for _ in range(size):
            index = max(range(len(remaining)), key=lambda i: score(remaining[i]))
            candidate = remaining.pop(index)
            acquired.append(candidate.id)
            counts.update(candidate.morphemes)
        return acquired


class ContextualMorphologyCoverageSampling:
    """Acquire utterances that introduce underrepresented morpheme contexts.

    Uses only morpheme sequences, never gold labels.
    Features include morpheme unigrams, bigrams, and trigrams.
    """

    def __init__(
        self,
        max_ngram: int = 3,
        length_alpha: float = 0.5,
    ):
        if max_ngram < 1:
            raise ValueError("max_ngram must be >= 1")
        if length_alpha < 0:
            raise ValueError("length_alpha must be >= 0")

        self.max_ngram = max_ngram
        self.length_alpha = length_alpha

    def _features(self, candidate):
        morphemes = candidate.morphemes
        features = set()

        for n in range(1, self.max_ngram + 1):
            for i in range(len(morphemes) - n + 1):
                features.add((n, tuple(morphemes[i:i + n])))

        return features

    def _feature_weight(self, feature, document_frequency):
        return 1.0

    def _feature_score(self, feature, document_frequency, selected_count):
        weight = self._feature_weight(feature, document_frequency)
        return weight * math.log1p(document_frequency) / math.sqrt(1 + selected_count)

    def select(
        self,
        pool,
        size,
        *,
        rng,
        model=None,
        morpheme_vocab=None,
        label_vocab=None,
        selected=(),
    ):
        _validate(pool, size)

        if size == 0:
            return []

        if not selected:
            return RandomSampling().select(
                pool, size, rng=rng
            )

        remaining = list(pool)
        rng.shuffle(remaining)

        selected_features = [
            self._features(ex) for ex in selected
        ]
        pool_features = [
            self._features(ex) for ex in remaining
        ]

        # Frequency in the already annotated examples.
        counts = Counter(
            feature
            for features in selected_features
            for feature in features
        )

        # Document frequency in the unlabeled pool.
        df = Counter(
            feature
            for features in pool_features
            for feature in features
        )

        def score(features, length):
            if not features:
                return 0.0

            gain = sum(
                self._feature_score(f, df[f], counts[f])
                for f in features
            )

            return gain / max(1, length) ** self.length_alpha

        acquired = []

        for _ in range(size):
            index = max(
                range(len(remaining)),
                key=lambda i: score(
                    pool_features[i],
                    len(remaining[i].morphemes),
                ),
            )

            candidate = remaining.pop(index)
            features = pool_features.pop(index)
            acquired.append(candidate.id)

            # Update coverage after every acquired utterance.
            counts.update(features)

        return acquired


class LinearContextualMorphologyCoverageSampling(ContextualMorphologyCoverageSampling):
    """Use raw pool frequency and linear penalties for coverage and length."""

    def __init__(self, max_ngram: int = 3):
        super().__init__(max_ngram=max_ngram, length_alpha=1.0)

    def _feature_score(self, feature, document_frequency, selected_count):
        return document_frequency / (1 + selected_count)


class WeightedContextualMorphologyCoverageSampling(ContextualMorphologyCoverageSampling):
    """Discount higher-order contexts and features occurring once in the pool."""

    def _feature_weight(self, feature, document_frequency):
        ngram_weight = {1: 1.0, 2: 0.5, 3: 0.25}.get(feature[0], 0.0)
        return ngram_weight * (0.25 if document_frequency == 1 else 1.0)


STRATEGIES = {
    "random": RandomSampling,
    "entropy": EntropySampling,
    "diversity": DiversitySampling,
    "morph_coverage": MorphologyCoverageSampling,
    "contextual_morph_coverage": ContextualMorphologyCoverageSampling,
    "contextual_morph_coverage_linear": LinearContextualMorphologyCoverageSampling,
    "contextual_morph_coverage_full_length": partial(
        ContextualMorphologyCoverageSampling, length_alpha=1.0
    ),
    "weighted_contextual_morph_coverage": WeightedContextualMorphologyCoverageSampling,
    "weighted_contextual_morph_coverage_full_length": partial(
        WeightedContextualMorphologyCoverageSampling, length_alpha=1.0
    ),
}
