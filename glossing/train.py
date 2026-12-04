"""Run reproducible pool-based active-learning simulations on labeled data."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import torch

from .data import LEX, build_vocab, read_examples
from .metrics import ambiguous_forms, learning_curve_summary, summarize_predictions
from .model import GlossTagger
from .plotting import save_experiment_plots, save_training_plot
from .selection import Candidate, STRATEGIES

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data/raw_sigmorphon 2023glossingST main data_v2-Nyangbo"


def make_batch(examples, morpheme_vocab, label_vocab, device):
    lengths = [len(ex.morphemes) for ex in examples]
    x = torch.zeros(len(examples), max(lengths), dtype=torch.long, device=device)
    y = torch.zeros_like(x)
    mask = torch.arange(x.size(1), device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]
    for i, ex in enumerate(examples):
        x[i, :lengths[i]] = torch.tensor([morpheme_vocab.get(m, 1) for m in ex.morphemes], device=device)
        # Unknown dev labels are never evaluated via these numeric placeholders.
        y[i, :lengths[i]] = torch.tensor([label_vocab.get(t, 0) for t in ex.labels], device=device)
    return x, y, mask


@torch.no_grad()
def evaluate(model, examples, morpheme_vocab, label_vocab, batch_size, device,
             ambiguous_morphemes=None):
    model.eval()
    labels = {i: label for label, i in label_vocab.items()}
    if ambiguous_morphemes is None:
        ambiguous_morphemes = set()
    predictions = []
    for offset in range(0, len(examples), batch_size):
        batch = examples[offset:offset + batch_size]
        x, _, mask = make_batch(batch, morpheme_vocab, label_vocab, device)
        emissions = model(x, mask)
        paths = model.crf.decode(emissions, mask)
        marginals = model.crf.marginals(emissions, mask)
        for b, (ex, path) in enumerate(zip(batch, paths)):
            probabilities = marginals[b, :len(path)].double()
            confidence = [probabilities[t, tag].item() for t, tag in enumerate(path)]
            gold_probability = [probabilities[t, label_vocab[gold]].item() if gold in label_vocab else 0.0
                                for t, gold in enumerate(ex.labels)]
            brier = (probabilities.square().sum(1) + 1
                     - 2 * torch.tensor(gold_probability, device=probabilities.device, dtype=probabilities.dtype)).tolist()
            predictions.append({
                "id": ex.id, "morphemes": ex.morphemes, "gold": ex.labels,
                "predicted": [labels[tag] for tag in path], "confidence": confidence,
                "gold_probability": gold_probability, "brier": brier,
                "ambiguous": [m in ambiguous_morphemes for m in ex.morphemes],
            })
    return summarize_predictions(predictions, label_vocab), predictions


def train_round(selected, dev, args, round_seed, checkpoint_path, ambiguous_morphemes=None):
    random.seed(round_seed)
    torch.manual_seed(round_seed)
    morpheme_vocab, label_vocab = build_vocab(selected)
    model = GlossTagger(len(morpheme_vocab), len(label_vocab), args.embedding_dim, args.hidden_size).to(args.device)
    ambiguous_morphemes = set(ambiguous_morphemes or ())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    rng = random.Random(round_seed)
    history, best_accuracy, best_state, best_epoch = [], -1.0, None, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(selected)
        rng.shuffle(order)
        total_loss = 0.0
        for offset in range(0, len(order), args.batch_size):
            batch = order[offset:offset + args.batch_size]
            x, y, mask = make_batch(batch, morpheme_vocab, label_vocab, args.device)
            optimizer.zero_grad()
            loss = model.crf.neg_log_likelihood(model(x, mask), y, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item() * len(batch)
        metrics, _ = evaluate(model, dev, morpheme_vocab, label_vocab, args.batch_size, args.device,
                              ambiguous_morphemes=ambiguous_morphemes)
        history.append({"epoch": epoch, "train_loss": total_loss / len(selected), **metrics})
        print(f"  epoch {epoch:02d}: loss={history[-1]['train_loss']:.4f} dev_accuracy={metrics['accuracy']:.4f}", flush=True)
        if metrics["accuracy"] > best_accuracy:
            best_accuracy, best_epoch = metrics["accuracy"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    metrics, predictions = evaluate(model, dev, morpheme_vocab, label_vocab, args.batch_size, args.device,
                              ambiguous_morphemes=ambiguous_morphemes)
    torch.save({
        "model_state": best_state,
        "model_config": {"num_morphemes": len(morpheme_vocab), "num_labels": len(label_vocab),
                         "embedding_dim": args.embedding_dim, "hidden_size": args.hidden_size},
        "morpheme_vocab": morpheme_vocab, "label_vocab": label_vocab,
        "selected_ids": [ex.id for ex in selected], "seed": round_seed,
        "evaluation_ambiguous_morphemes": sorted(ambiguous_morphemes),
        "best_epoch": best_epoch, "dev_metrics": metrics,
    }, checkpoint_path)
    return model, morpheme_vocab, label_vocab, {"best_epoch": best_epoch, "dev_metrics": metrics, "history": history}, predictions


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = GlossTagger(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint["morpheme_vocab"], checkpoint["label_vocab"]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(args):
    for name in ("initial_size", "rounds", "epochs", "batch_size", "embedding_dim", "hidden_size", "threads"):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if args.acquisition_size < 0 or (args.rounds > 1 and args.acquisition_size == 0):
        raise ValueError("acquisition_size must be positive for multiple rounds")
    if args.learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if args.train.resolve() == args.dev.resolve():
        raise ValueError("Training and dev files must differ")
    train, dev = read_examples(args.train), read_examples(args.dev)
    if not any(label != LEX for ex in dev for label in ex.labels):
        raise ValueError("Dev set has no grammatical tokens to evaluate")
    if args.initial_size > len(train):
        raise ValueError(f"initial_size exceeds {len(train)} training utterances")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output directory is nonempty; choose a new directory to preserve prior runs")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    evaluation_ambiguity = ambiguous_forms(train)
    selector = STRATEGIES[args.strategy]()
    rng = random.Random(args.seed)
    remaining = {ex.id: ex for ex in train}
    selected = []
    model = morpheme_vocab = label_vocab = None
    results = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "torch_version": str(torch.__version__),
        "data_sha256": {split: hashlib.sha256(path.read_bytes()).hexdigest() for split, path in [("train", args.train), ("dev", args.dev)]},
        "evaluation": {"ambiguity_reference": "full_training_split_normalized_labels",
                       "ambiguous_morphemes": sorted(evaluation_ambiguity),
                       "macro_f1_labels": sorted({y for ex in dev for y in ex.labels}),
                       "confidence": "CRF marginal of Viterbi-assigned label"},
        "train_utterances": len(train), "dev_utterances": len(dev), "rounds": [],
    }
    for round_index in range(args.rounds):
        size = args.initial_size if round_index == 0 else min(args.acquisition_size, len(remaining))
        if not size:
            break
        pool = [Candidate(ex.id, ex.morphemes) for ex in remaining.values()]
        acquired = selector.select(
            pool, size, rng=rng, model=model, morpheme_vocab=morpheme_vocab,
            label_vocab=label_vocab,
            selected=tuple(Candidate(ex.id, ex.morphemes) for ex in selected))
        if len(acquired) != size or len(set(acquired)) != size or not set(acquired) <= remaining.keys():
            raise ValueError("Strategy must return the requested number of distinct IDs from the pool")
        selected.extend(remaining.pop(id_) for id_ in acquired)
        round_dir = args.output / f"round_{round_index:03d}"
        round_dir.mkdir()
        print(f"Round {round_index}: {len(selected)} selected, {len(remaining)} remaining", flush=True)
        model, morpheme_vocab, label_vocab, report, predictions = train_round(
            selected, dev, args, args.seed + round_index, round_dir / "best.pt", evaluation_ambiguity)
        report.update({"round": round_index, "selected_count": len(selected), "remaining_count": len(remaining),
                       "selected_morphemes": sum(len(ex.morphemes) for ex in selected),
                       "acquired_ids": acquired, "selected_ids": [ex.id for ex in selected]})
        write_json(round_dir / "metrics.json", report)
        write_json(round_dir / "dev_predictions.json", predictions)
        results["rounds"].append(report)
        results["learning_curve_summary"] = learning_curve_summary(results["rounds"])
        write_json(args.output / "results.json", results)
        save_training_plot(report, round_dir / "training.png")
        save_experiment_plots(results, args.output)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DEFAULT_DATA / "nyb-train-track2-uncovered")
    parser.add_argument("--dev", type=Path, default=DEFAULT_DATA / "nyb-dev-track2-uncovered")
    parser.add_argument("--output", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--initial-size", type=int, default=100, help="Initial number of whole training utterances")
    parser.add_argument("--acquisition-size", type=int, default=100, help="New utterances per subsequent round")
    parser.add_argument("--rounds", type=int, default=1, help="Total training rounds, including initial training")
    parser.add_argument("--strategy", choices=sorted(STRATEGIES), default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=128, help="LSTM hidden size per direction")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    try:
        run(args)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
