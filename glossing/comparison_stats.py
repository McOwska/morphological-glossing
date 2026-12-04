"""Paired, utterance-clustered resampling for saved-run comparisons.

Differences are always B minus A. These tests condition on fitted models; they
are not a replacement for experiments across independent training seeds.
"""
import itertools

import numpy as np

PREDICTION_METRICS = ("accuracy", "all_token_accuracy", "grammatical_macro_f1")


def holm_adjust(p_values):
    """Holm step-down family-wise correction, leaving unavailable tests as NaN."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(p.shape, np.nan)
    indices = np.flatnonzero(np.isfinite(p))
    order = indices[np.argsort(p[indices])]
    if len(order):
        adjusted[order] = np.minimum(1, np.maximum.accumulate(
            p[order] * np.arange(len(order), 0, -1)))
    return adjusted


def _prediction_counts(predictions, classes):
    k = len(classes)
    lookup = {label: i for i, label in enumerate(classes)}
    rows = np.zeros((len(predictions), 4 + 3 * k))
    for row, example in zip(rows, predictions):
        gold, predicted = example["gold"], example["predicted"]
        if not gold or len(gold) != len(predicted):
            raise ValueError("Predictions require nonempty, aligned gold and predicted sequences")
        for g, p in zip(gold, predicted):
            row[0] += g == p
            row[1] += 1
            row[2] += (g != "LEX") and g == p
            row[3] += g != "LEX"
            if g in lookup:
                row[4 + 2 * k + lookup[g]] += 1
                row[4 + lookup[g]] += g == p
            if p in lookup:
                row[4 + k + lookup[p]] += 1
    return rows


def _scores(totals):
    k = (totals.shape[-1] - 4) // 3
    def divide(a, b):
        return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b != 0)
    grammatical = divide(totals[..., 2], totals[..., 3])
    overall = divide(totals[..., 0], totals[..., 1])
    if k:
        numerator = 2 * totals[..., 4:4 + k]
        denominator = totals[..., 4 + k:4 + 2 * k] + totals[..., 4 + 2 * k:]
        # Fixed full-dev grammatical class set, including absent bootstrap classes.
        f1 = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0).mean(-1)
    else:
        f1 = np.full_like(overall, np.nan)
    return np.stack((grammatical, overall, f1), axis=-1)


def _swap_batches(n, samples, rng, batch_size=256):
    """Enumerate small null spaces; otherwise sample swaps with replacement."""
    exact = n <= 16
    if exact:
        iterator = itertools.product((0, 1), repeat=n)
        while batch := list(itertools.islice(iterator, batch_size)):
            yield np.asarray(batch, dtype=float), exact
    else:
        for offset in range(0, samples, batch_size):
            yield rng.integers(0, 2, size=(min(batch_size, samples - offset), n)), exact


def _randomization_pvalues(observed, generator, evaluate):
    extreme = np.zeros(np.shape(observed), dtype=int)
    count = 0
    for swaps, exact in generator:
        differences = evaluate(swaps)
        extreme += np.sum(np.abs(differences) >= np.abs(observed) - 1e-12, axis=0)
        count += len(swaps)
    p = extreme / count if exact else (extreme + 1) / (count + 1)
    return np.where(np.isfinite(observed), p, np.nan), count, exact


def paired_prediction_test(a, b, *, samples=10000, bootstraps=5000, seed=42):
    """Two-sided paired randomization and percentile bootstrap difference CIs.

    Swap complete prediction sequences per utterance. Bootstrap the same dev
    utterance indices for A and B; preserve token-weighted corpus accuracy and
    recompute corpus macro-F1 rather than averaging utterance F1 values.
    """
    if samples < 1 or bootstraps < 1:
        raise ValueError("Resampling counts must be positive")
    if not a or len(a) != len(b):
        raise ValueError("Paired prediction lists must be nonempty and equally long")
    if len({ex["id"] for ex in a}) != len(a):
        raise ValueError("Dev utterance IDs must be unique")
    for left, right in zip(a, b):
        if left["id"] != right["id"] or list(left["gold"]) != list(right["gold"]):
            raise ValueError("Predictions must have identical ordered IDs and gold labels")
    classes = sorted({g for ex in a for g in ex["gold"] if g != "LEX"})
    ca, cb = _prediction_counts(a, classes), _prediction_counts(b, classes)
    sa, sb = ca.sum(0), cb.sum(0)
    observed = _scores(sb) - _scores(sa)
    rng = np.random.default_rng(seed)
    def permuted(swaps):
        pa = sa + swaps @ (cb - ca)
        return _scores(sa + sb - pa) - _scores(pa)
    p, count, exact = _randomization_pvalues(observed, _swap_batches(len(a), samples, rng), permuted)
    draws = []
    for offset in range(0, bootstraps, 256):
        weights = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), size=min(256, bootstraps - offset))
        draws.append(_scores(weights @ cb) - _scores(weights @ ca))
    draws = np.concatenate(draws)
    results = []
    for j, metric in enumerate(PREDICTION_METRICS):
        valid = draws[np.isfinite(draws[:, j]), j]
        low, high = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
        results.append({"metric": metric, "A score": _scores(sa)[j], "B score": _scores(sb)[j],
                        "Difference B-A": observed[j], "CI low": low, "CI high": high,
                        "p raw": p[j], "Utterances": len(a), "Valid bootstrap draws": len(valid),
                        "Null draws": count, "Test": "Exact paired randomization" if exact else "Monte Carlo paired randomization"})
    return results


def paired_seed_test(differences, *, samples=10000, bootstraps=5000, seed=42):
    """Two-sided sign-flip test of mean paired-seed differences in AULC."""
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Supply a nonempty finite vector of paired differences")
    if samples < 1 or bootstraps < 1:
        raise ValueError("Resampling counts must be positive")
    output = {"Matched seeds": len(values), "Difference B-A": values.mean(),
              "CI low": np.nan, "CI high": np.nan, "p raw": np.nan, "Null draws": 0}
    if len(values) < 2:
        return output
    rng = np.random.default_rng(seed)
    p, count, exact = _randomization_pvalues(
        np.asarray([values.mean()]), _swap_batches(len(values), samples, rng),
        lambda swaps: ((1 - 2 * swaps) @ values / len(values))[:, None])
    draws = rng.choice(values, size=(bootstraps, len(values)), replace=True).mean(1)
    low, high = np.percentile(draws, [2.5, 97.5])
    output.update({"CI low": low, "CI high": high, "p raw": p[0], "Null draws": count,
                   "Test": "Exact paired sign-flip" if exact else "Monte Carlo paired sign-flip"})
    return output
