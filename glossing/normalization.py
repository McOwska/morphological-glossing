"""Reviewed annotation rules from data_analysis.ipynb."""
import re

LABEL_NORMALIZATION = {
    "COMITATIVE": "COM",
    "PRES": "PRS",
    "Poss": "POSS",
    "IPL": "1PL",  # Assumed transcription typo: capital I for digit 1.
    "VENTIVE": "VENITIVE",
    "ADDRESSIVE_PARTICLE": "ADDR",
    "ISG": "1SG",  # Assumed transcription typo: capital I for digit 1.
}

LEXICAL_NORMALIZATION = {'skiN': 'skin', 'grouNd': 'ground', 'maN': 'man', 'old_persoN': 'old_person', 'set_dowN': 'set_down'}

GLOSS_REPAIRS = {
    "everyCM": "every-CM", "comeREL": "come-REL",
    "comeCM": "come-CM", "bloodAM": "blood-AM",
    "DEF1PL": "DEF-1PL", "ADDRESSIVE-PARTICLE": "ADDR",
}

GLOSS_REPAIRS.update({'1PLCM': '1PL-CM', 'DEFgive': 'DEF-give', 'DEFjust': 'DEF-just', 'TP3SG': 'TP-3SG', 'atCM': 'at-CM', 'be_DEF': 'be-DEF', 'climb_upCM': 'climb_up-CM', 'everythingAM': 'everything-AM', 'giveCM': 'give-CM', 'inside1SG': 'inside-1SG', 'justSCONN': 'just-SCONN', 'orCM:PL': 'or-CM:PL', 'place3SG:Poss': 'place-3SG:POSS', 'say3PL': 'say-3PL', 'say3SG': 'say-3SG', 'thenCM': 'then-CM', 'typeCM': 'type-CM', 'underneathCM': 'underneath-CM', 'wellCM': 'well-CM', 'yes3SG': 'yes-3SG'})

def normalize_gloss(gloss):
    if gloss in GLOSS_REPAIRS:
        return GLOSS_REPAIRS[gloss]
    if gloss in LEXICAL_NORMALIZATION:
        return LEXICAL_NORMALIZATION[gloss]
    # Preserve separators; person-number units such as 1PL stay intact.
    return "".join(
        LABEL_NORMALIZATION.get(part, part)
        for part in re.split(r"([:.;])", gloss)
    )

def is_grammatical_gloss(gloss):
    normalized = normalize_gloss(gloss)
    # Include mixed grammatical–lexical compounds, e.g. NEG:be.
    return normalized.isupper() or (
        ":" in normalized
        and any(part.isupper() for part in normalized.split(":"))
    )
