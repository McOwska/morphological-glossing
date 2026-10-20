"""Read aligned SIGMORPHON track-2 utterances without using POS or translations."""
from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata

from .normalization import is_grammatical_gloss, normalize_gloss

LEX = "LEX"


@dataclass(frozen=True)
class Example:
    id: str
    morphemes: tuple[str, ...]
    labels: tuple[str, ...]


def read_examples(path: str | Path) -> list[Example]:
    path = Path(path)
    examples = []
    for number, record in enumerate(re.split(r"\n\s*\n", path.read_text(encoding="utf-8").strip()), 1):
        fields = {}
        for line in record.splitlines():
            parts = line.strip().split(maxsplit=1)
            if parts and parts[0] in (r"\m", r"\g"):
                if parts[0] in fields:
                    raise ValueError(f"{path}:{number}: duplicate {parts[0]} tier")
                fields[parts[0]] = parts[1] if len(parts) == 2 else ""
        if not fields:
            continue
        location = f"{path}:{number}"
        if set(fields) != {r"\m", r"\g"}:
            raise ValueError(f"{location}: missing morpheme/gloss tier (use uncovered track-2 data)")
        words = fields[r"\m"].split()
        gloss_words = fields[r"\g"].replace("ADDRESSIVE-PARTICLE", "ADDRESSIVE_PARTICLE").split()
        if len(words) != len(gloss_words):
            raise ValueError(f"{location}: unequal word counts")
        morphemes, labels = [], []
        for word, gloss_word in zip(words, gloss_words):
            segments, glosses = re.split(r"[-=]", word), re.split(r"[-=]", gloss_word)
            if len(segments) != len(glosses):
                raise ValueError(f"{location}: unequal segment counts: {word!r} / {gloss_word!r}")
            for segment, gloss in zip(segments, glosses):
                # Matched trailing boundaries carry no token on either tier.
                if not segment and not gloss:
                    continue
                if not segment or not gloss:
                    raise ValueError(f"{location}: empty morpheme or gloss")
                normalized = normalize_gloss(gloss)
                # Repairs such as DEF1PL -> DEF-1PL remain ONE aligned target.
                # Mixed lexical/grammatical repairs retain their complete label.
                grammatical = any(is_grammatical_gloss(p) for p in re.split(r"[-=]", normalized))
                morphemes.append(unicodedata.normalize("NFC", segment))
                labels.append(normalized if grammatical else LEX)
        if not morphemes:
            raise ValueError(f"{location}: empty utterance")
        examples.append(Example(f"{path.name}:{number}", tuple(morphemes), tuple(labels)))
    if not examples:
        raise ValueError(f"{path}: no labeled utterances")
    return examples


def build_vocab(examples):
    # Only selected labeled training utterances contribute vocabulary/labels.
    morphemes = {"<PAD>": 0, "<UNK>": 1}
    for morph in sorted({m for ex in examples for m in ex.morphemes}):
        if morph not in morphemes:
            morphemes[morph] = len(morphemes)
    labels = {label: i for i, label in enumerate(sorted({LEX} | {y for ex in examples for y in ex.labels}))}
    return morphemes, labels
