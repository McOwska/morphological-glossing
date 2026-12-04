"""Evaluate the preselected 500-utterance checkpoints on Nyangbo test data.

Run from the repository root: venv/bin/python scripts/evaluate_final_test.py
The output is deliberately separate from training and dev comparison artifacts.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from glossing.data import read_examples
from glossing.train import DEFAULT_DATA, evaluate, load_checkpoint

EXPERIMENT = ROOT / "runs/compare_step25_seed42"
OUTPUT = EXPERIMENT / "final_test_500"
TEST = DEFAULT_DATA / "nyb-test-track2-uncovered"
METHODS = ("random", "contextual_morph_coverage", "weighted_contextual_morph_coverage")
SEEDS = (42, 123, 456)
METRICS = ("accuracy", "all_token_accuracy", "grammatical_macro_f1", "macro_f1",
           "ambiguous_grammatical_accuracy", "grammatical_confidence_weighted_error",
           "grammatical_brier_score")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    seeds = tuple(args.seeds)
    output = args.output.resolve()
    if len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Seeds must be unique nonnegative integers")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {output}")
    test = read_examples(TEST)
    torch.set_num_threads(1)
    runs = []
    initial_by_seed = {}
    shared_hashes = None
    protocol = None
    for method in METHODS:
        for seed in seeds:
            path = EXPERIMENT / method / f"seed_{seed}"
            result = json.loads((path / "results.json").read_text(encoding="utf-8"))
            config, rounds = result["config"], result["rounds"]
            if (config["strategy"] != method or config["seed"] != seed or
                    config["initial_size"] != 50 or config["acquisition_size"] != 25 or
                    config["rounds"] != 19 or len(rounds) != 19 or
                    rounds[-1]["selected_count"] != 500):
                raise ValueError(f"Unexpected or incomplete run: {path}")
            settings = tuple(config.get(k) for k in ("epochs", "batch_size", "embedding_dim", "hidden_size", "learning_rate"))
            if protocol is None:
                protocol = settings
            elif settings != protocol:
                raise ValueError(f"Training settings differ: {path}")
            hashes = result["data_sha256"]
            if shared_hashes is None:
                shared_hashes = hashes
            elif hashes != shared_hashes:
                raise ValueError(f"Training/dev hashes differ: {path}")
            initial = set(rounds[0]["selected_ids"])
            if seed in initial_by_seed and initial != initial_by_seed[seed]:
                raise ValueError(f"Initial selection differs for seed {seed}: {path}")
            initial_by_seed[seed] = initial
            checkpoint_path = path / f"round_{rounds[-1]['round']:03d}" / "best.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if set(checkpoint["selected_ids"]) != set(rounds[-1]["selected_ids"]):
                raise ValueError(f"Checkpoint and result selected IDs differ: {path}")
            if "evaluation_ambiguous_morphemes" not in checkpoint:
                raise ValueError(f"Missing training ambiguity reference: {path}")
            runs.append((method, seed, path, config, rounds[-1], checkpoint_path, checkpoint))

    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for method, seed, path, config, final, checkpoint_path, checkpoint in runs:
        model, morph_vocab, label_vocab = load_checkpoint(checkpoint_path)
        scores, predictions = evaluate(model, test, morph_vocab, label_vocab, config["batch_size"], "cpu",
                                       ambiguous_morphemes=set(checkpoint["evaluation_ambiguous_morphemes"]))
        row = {"method": method, "seed": seed, "selected_utterances": final["selected_count"],
               "selected_morphemes": final.get("selected_morphemes"), "best_epoch": final["best_epoch"],
               **{key: scores.get(key) for key in METRICS}}
        rows.append(row)
        dest = output / method / f"seed_{seed}"
        dest.mkdir(parents=True, exist_ok=True)
        write_json(dest / "metrics.json", {"test_path": str(TEST.relative_to(ROOT)), "test_sha256": sha256(TEST),
                   "checkpoint": str(checkpoint_path.relative_to(ROOT)), "checkpoint_sha256": sha256(checkpoint_path),
                   "training_data_hashes": shared_hashes, "metrics": scores})
        write_json(dest / "predictions.json", predictions)
        print(f"{method} seed {seed}: grammatical accuracy {scores['accuracy']:.4f}", flush=True)

    with (output / "per_seed.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    summary = []
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        for metric in METRICS:
            values = [r[metric] for r in group if r[metric] is not None]
            summary.append({"method": method, "metric": metric, "n": len(values),
                            "mean": statistics.mean(values) if values else None,
                            "sample_sd": statistics.stdev(values) if len(values) > 1 else None})
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys()); writer.writeheader(); writer.writerows(summary)
    write_json(output / "manifest.json", {"test_path": str(TEST.relative_to(ROOT)), "test_sha256": sha256(TEST),
               "test_utterances": len(test), "methods": METHODS, "seeds": seeds,
               "budget_utterances": 500, "selection": "final acquisition round; checkpoint selected on dev grammatical accuracy",
               "training_data_hashes": shared_hashes, "training_settings": protocol})
    print(f"Saved test evaluation to {output}")


if __name__ == "__main__":
    main()
