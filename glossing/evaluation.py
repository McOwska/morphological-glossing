"""Post-training metrics and exact linear-chain CRF token marginals."""
from collections import Counter

import torch


def macro_f1(gold, predicted, classes):
    """Average F1 over an explicit, fixed class set; undefined scores are zero.

    Keep all token positions when excluding LEX from ``classes`` so that
    grammatical predictions at lexical positions still count as false positives.
    """
    if len(gold) != len(predicted):
        raise ValueError("Gold and predicted sequences must have equal length")
    classes = tuple(classes)
    if not classes:
        return float("nan")
    gold_counts, predicted_counts = Counter(gold), Counter(predicted)
    correct = Counter(g for g, p in zip(gold, predicted) if g == p)
    return sum(2 * correct[c] / (gold_counts[c] + predicted_counts[c])
               if gold_counts[c] + predicted_counts[c] else 0.0
               for c in classes) / len(classes)


@torch.no_grad()
def crf_token_marginals(crf, emissions, mask):
    """Return P(y_t=c | complete utterance) via log-space forward--backward.

    Uses float64 for inference, includes start/end and transition scores, and
    returns zeros at padding positions. Masked sequences must be nonempty and
    right-padded, matching the tagger's input convention.
    """
    if emissions.ndim != 3 or mask.shape != emissions.shape[:2]:
        raise ValueError("Expected emissions [batch, time, labels] and mask [batch, time]")
    if mask.dtype != torch.bool or mask.size(1) == 0 or not mask[:, 0].all():
        raise ValueError("Mask must be boolean and sequences must be nonempty")
    if (mask[:, 1:] & ~mask[:, :-1]).any():
        raise ValueError("Mask must use right padding")
    scores = emissions.double()
    start, end, transitions = crf.start.double(), crf.end.double(), crf.transitions.double()
    alpha = [start + scores[:, 0]]
    for t in range(1, scores.size(1)):
        next_alpha = torch.logsumexp(alpha[-1].unsqueeze(2) + transitions, dim=1) + scores[:, t]
        alpha.append(torch.where(mask[:, t, None], next_alpha, alpha[-1]))
    log_z = torch.logsumexp(alpha[-1] + end, dim=1)
    beta = end.expand_as(alpha[-1])
    marginals = torch.zeros_like(scores)
    for t in range(scores.size(1) - 1, -1, -1):
        probabilities = (alpha[t] + beta - log_z[:, None]).exp()
        marginals[:, t] = torch.where(mask[:, t, None], probabilities, 0.0)
        if t:
            previous_beta = torch.logsumexp(
                transitions + scores[:, t, None, :] + beta[:, None, :], dim=2)
            beta = torch.where(mask[:, t, None], previous_beta, end)
    return marginals
