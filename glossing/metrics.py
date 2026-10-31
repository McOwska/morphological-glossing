"""Metrics for normalized morpheme labels and acquisition learning curves."""
from collections import Counter, defaultdict

from .data import LEX

# False denotes a loss (lower is better).
CURVE_METRICS = {
    "accuracy": ("Grammatical accuracy", True),
    "all_token_accuracy": ("Overall accuracy (LEX collapsed)", True),
    "grammatical_macro_f1": ("Grammatical macro-F1", True),
    "ambiguous_accuracy": ("Ambiguous morpheme accuracy", True),
    "ambiguous_grammatical_accuracy": ("Ambiguous grammatical accuracy", True),
    "confidence_weighted_error": ("Confidence-weighted error", False),
    "grammatical_confidence_weighted_error": ("Grammatical confidence-weighted error", False),
    "brier_score": ("Brier score", False),
    "grammatical_brier_score": ("Grammatical Brier score", False),
}


def ambiguous_forms(examples):
    """Ambiguity uses normalized labels, including LEX, in a reference training set."""
    labels = defaultdict(set)
    for example in examples:
        for morph, label in zip(example.morphemes, example.labels):
            labels[morph].add(label)
    return {morph for morph, values in labels.items() if len(values) > 1}


def summarize_predictions(predictions, label_vocab):
    gold_counts, predicted_counts, true_positives = Counter(), Counter(), Counter()
    counts = Counter()
    losses = Counter()
    for example in predictions:
        for gold, pred, confidence, brier, ambiguous in zip(
            example["gold"], example["predicted"], example["confidence"],
            example["brier"], example["ambiguous"], strict=True,
        ):
            gold_counts[gold] += 1
            predicted_counts[pred] += 1
            correct = gold == pred
            if correct:
                true_positives[gold] += 1
            counts["unseen_label_tokens"] += gold not in label_vocab
            subsets = ["all"]
            if gold != LEX:
                subsets.append("grammatical")
            if ambiguous:
                subsets.append("ambiguous")
                if gold != LEX:
                    subsets.append("ambiguous_grammatical")
            for subset in subsets:
                counts[f"{subset}_tokens"] += 1
                counts[f"{subset}_correct"] += correct
                losses[f"{subset}_confidence_weighted_error"] += confidence * (not correct)
                losses[f"{subset}_brier_score"] += brier
    metrics = {key: counts[key] for key in (
        "all_tokens", "all_correct", "grammatical_tokens", "grammatical_correct",
        "ambiguous_tokens", "ambiguous_correct", "ambiguous_grammatical_tokens",
        "ambiguous_grammatical_correct", "unseen_label_tokens",
    )}
    for subset, name in (("all", "all_token_accuracy"), ("grammatical", "accuracy"),
                         ("ambiguous", "ambiguous_accuracy"),
                         ("ambiguous_grammatical", "ambiguous_grammatical_accuracy")):
        n = counts[f"{subset}_tokens"]
        metrics[name] = counts[f"{subset}_correct"] / n if n else None
        if subset in ("all", "grammatical"):
            for loss in ("confidence_weighted_error", "brier_score"):
                key = loss if subset == "all" else f"{subset}_{loss}"
                metrics[key] = losses[f"{subset}_{loss}"] / n if n else None
    # Gold-supported classes are fixed for a fixed evaluation split, even if not learned yet.
    per_label = {}
    for label in sorted(gold_counts):
        tp, support, predicted = true_positives[label], gold_counts[label], predicted_counts[label]
        per_label[label] = {
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / support,
            "f1": 2 * tp / (support + predicted), "support": support,
        }
    metrics["per_label"] = per_label
    for key, labels in (
        ("macro_f1", list(per_label)),
        ("grammatical_macro_f1", [label for label in per_label if label != LEX]),
    ):
        metrics[key] = sum(per_label[label]["f1"] for label in labels) / len(labels) if labels else None
    return metrics


def learning_curve_summary(rounds):
    """Trapezoidal AULC on observed budgets only; no extrapolation or missing-point bridging."""
    summary = {}
    for budget in ("selected_count", "selected_morphemes"):
        x = [r[budget] for r in rounds]
        if any(right <= left for left, right in zip(x, x[1:])):
            raise ValueError("Learning-curve budgets must strictly increase")
        scores = {}
        for metric, (_, higher_is_better) in CURVE_METRICS.items():
            y = [r["dev_metrics"].get(metric) for r in rounds]
            valid = len(x) >= 2 and all(value is not None for value in y)
            area = sum((b - a) * (c + d) / 2 for a, b, c, d in zip(x, x[1:], y, y[1:])) if valid else None
            scores[metric] = {
                "area": area,
                "normalized_area": area / (x[-1] - x[0]) if valid else None,
                "higher_is_better": higher_is_better,
            }
        summary[budget] = {"start": x[0] if x else None, "end": x[-1] if x else None, "metrics": scores}
    return summary
