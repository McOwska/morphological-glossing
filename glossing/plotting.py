"""Save learning curves without opening a graphical window."""
from .metrics import CURVE_METRICS

from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


def save_training_plot(report, path):
    history = report["history"]
    epochs = [entry["epoch"] for entry in history]
    best_epoch = report["best_epoch"]

    figure = Figure(figsize=(11, 4.2), layout="constrained")
    FigureCanvasAgg(figure)
    loss_ax, accuracy_ax = figure.subplots(1, 2)

    loss_ax.plot(epochs, [entry["train_loss"] for entry in history], color="#2563eb")
    loss_ax.set(title="Training loss", ylabel="Mean sequence negative log-likelihood")

    accuracy_ax.plot(epochs, [entry["accuracy"] for entry in history],
                     label="Grammatical glosses", color="#15803d")
    accuracy_ax.plot(epochs, [entry["all_token_accuracy"] for entry in history],
                     label="All tokens (including LEX)", color="#9333ea")
    accuracy_ax.axvline(best_epoch, color="#64748b", linestyle="--",
                        label=f"Best checkpoint: epoch {best_epoch}")
    accuracy_ax.set(title="Dev accuracy", ylabel="Accuracy", ylim=(0, 1))
    accuracy_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    accuracy_ax.legend(loc="best", fontsize="small")

    for axis in (loss_ax, accuracy_ax):
        axis.set_xlabel("Epoch")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_xlim(epochs[0] - 0.5, epochs[-1] + 0.5)
        axis.grid(alpha=0.2)

    figure.suptitle(f"Round {report['round']} — {report['selected_count']} training utterances")
    figure.savefig(path, dpi=160)


def save_experiment_plots(results, output_dir):
    """Summarize completed rounds; refresh after each acquisition round."""
    rounds = results["rounds"]
    if not rounds:
        return

    figure = Figure(figsize=(7.5, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    sizes = [report["selected_count"] for report in rounds]
    for metric, label, color in (
        ("accuracy", "Grammatical glosses", "#15803d"),
        ("all_token_accuracy", "All tokens (including LEX)", "#9333ea"),
    ):
        accuracies = [report["dev_metrics"][metric] for report in rounds]
        axis.plot(sizes, accuracies,
                  marker="o", label=label, color=color)
        threshold = 0.75 if metric == "accuracy" else 0.85
        above = [(size, accuracy) for size, accuracy in zip(sizes, accuracies)
                 if accuracy > threshold]
        if above:
            axis.scatter([size for size, _ in above], [accuracy for _, accuracy in above],
                         marker="*", s=170, color=color, edgecolors="#1f2937",
                         linewidths=0.8, zorder=4,
                         label=f"{label}: above {threshold:.0%}")
    axis.set(title="Dev accuracy at each round's best checkpoint",
             xlabel="Selected training utterances (cumulative)", ylabel="Dev accuracy", ylim=(0, 1))
    axis.axhline(0.75, color="#64748b", linestyle="--", label="Grammatical threshold: 75%")
    axis.axhline(0.85, color="#9333ea", linestyle=":", label="Overall threshold: 85%")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.grid(alpha=0.2)
    axis.legend(loc="best")
    figure.savefig(output_dir / "acquisition_curve.png", dpi=160)
    save_metric_acquisition_plots(results, output_dir)

    figure = Figure(figsize=(15, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3)
    metrics = ("train_loss", "accuracy", "all_token_accuracy")
    for index, report in enumerate(rounds):
        color = (colormaps["tab20"](index) if len(rounds) <= 20
                 else colormaps["turbo"](index / (len(rounds) - 1)))
        history = report["history"]
        epochs = [entry["epoch"] for entry in history]
        label = f"Round {report['round']} ({report['selected_count']} utterances)"
        for axis, metric in zip(axes, metrics):
            axis.plot(epochs, [entry[metric] for entry in history],
                      color=color, label=label, marker="o" if len(epochs) == 1 else None)
    for axis, title in zip(axes, ("Training loss", "Dev: grammatical glosses", "Dev: all tokens (including LEX)")):
        axis.set(title=title, xlabel="Epoch within round")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Mean sequence negative log-likelihood")
    for axis in axes[1:]:
        axis.set(ylabel="Accuracy", ylim=(0, 1))
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[-1].legend(title="Acquisition round", loc="upper left",
                    bbox_to_anchor=(1.02, 1), fontsize="small")
    figure.suptitle("Learning curves across acquisition rounds")
    figure.savefig(output_dir / "learning_curves.png", dpi=160)


def save_metric_acquisition_plots(results, output_dir):
    """Plot every evaluation metric against both annotation-cost proxies."""
    for budget, xlabel in (("selected_count", "Selected utterances (cumulative)"),
                           ("selected_morphemes", "Selected morphemes (cumulative)")):
        figure = Figure(figsize=(14, 11), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots(3, 3).flat
        sizes = [report[budget] for report in results["rounds"]]
        for axis, (metric, (title, higher_is_better)) in zip(axes, CURVE_METRICS.items()):
            values = [report["dev_metrics"][metric] for report in results["rounds"]]
            # NaNs leave gaps rather than joining across undefined subsets.
            axis.plot(sizes, [float("nan") if v is None else v for v in values], marker="o")
            upper = 2 if "brier" in metric else 1
            axis.set(title=title, xlabel=xlabel, ylim=(0, upper),
                     ylabel="Higher is better" if higher_is_better else "Lower is better")
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            if upper == 1:
                axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            axis.grid(alpha=0.2)
        figure.suptitle("Dev metrics at each round's best grammatical-accuracy checkpoint")
        figure.savefig(output_dir / f"acquisition_metrics_{budget}.png", dpi=160)
