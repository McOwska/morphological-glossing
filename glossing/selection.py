"""Acquisition strategies receive morphemes, never the pool's gold labels."""
from dataclasses import dataclass
import random
from typing import Protocol


@dataclass(frozen=True)
class Candidate:
    id: str
    morphemes: tuple[str, ...]


class SelectionStrategy(Protocol):
    def select(self, pool: list[Candidate], size: int, *, rng: random.Random,
               model=None, morpheme_vocab=None, label_vocab=None) -> list[str]: ...


class RandomSampling:
    def select(self, pool, size, *, rng, model=None, morpheme_vocab=None, label_vocab=None):
        if size < 0 or size > len(pool):
            raise ValueError("Sample size must be between zero and the remaining pool size")
        return [candidate.id for candidate in rng.sample(pool, size)]


STRATEGIES = {"random": RandomSampling}
