[README.md of the project was generated using the GPT-6.1 Sol through Codex]

# Morphological Glossing

A morpheme-only baseline for grammatical glossing of Nyangbo data from SIGMORPHON 2023, with random data acquisition and retraining.

The model uses **64-dimensional morpheme embeddings → one-layer BiLSTM (128 hidden units per direction) → CRF**, inspired by [Shimoji (2026)](https://arxiv.org/html/2607.13372v1#S3.SS3). It requires segmented input, uses no POS features, and maps lexical glosses to `LEX`.

## Training

Run from the repository root using Python 3.10+ and the project virtual environment:

```sh
venv/bin/python -m pip install -r requirements.txt
venv/bin/python -m glossing.train \
  --initial-size 100 --acquisition-size 100 --rounds 5 \
  --seed 42 --output runs/random_five_rounds
```

This samples whole utterances without replacement and trains on 100, 200, 300, 400, then 500 utterances. Each round trains **from scratch on the cumulative selected set**. This is an offline simulation using existing annotations; dev remains fixed and test data is not used.

Defaults: local Nyangbo uncovered track-2 train/dev files, Adam (`lr=0.001`), batch size 16, and 40 epochs. Override data paths with `--train PATH --dev PATH`; see `--help` for all options. Use a new output directory for each run.

The best checkpoint is selected by **dev grammatical-gloss accuracy**, excluding gold `LEX` positions. Overall accuracy includes `LEX`; unseen dev labels count as errors.

## Results

The output folder contains:

- `results.json`: configuration, selected examples, and metrics across rounds.
- `acquisition_curve.png`: dev accuracy versus selected utterances at each round's best checkpoint.
- `learning_curves.png`: epoch curves for loss and both dev accuracies, colored by round.
- `round_*/`: checkpoint (`best.pt`), epoch metrics (`metrics.json`), predictions (`dev_predictions.json`), and a round-specific plot (`training.png`).

Plots update automatically after each round. Add future acquisition strategies in `glossing/selection.py`.

## Analysis and tests

[data_analysis.ipynb](data_analysis.ipynb) explores label normalization, class distributions, and ambiguous morphemes. Outputs go to `data/classes/` and `figures/`. Project notes: [Overleaf report](https://www.overleaf.com/read/jbnhcfxynjbs#91bde9).

[baseline_evaluation.ipynb](baseline_evaluation.ipynb) evaluates the saved `runs/random_100_full` baseline: per-round accuracy and macro-F1, ambiguous-morpheme accuracy, CRF confidence-weighted error, training plots, annotation-budget thresholds, and final dev errors by label. It includes learning curves and raw/normalized areas on both utterance and morpheme budgets. Macro-F1 averages over fixed gold-supported dev classes; grammatical F1 excludes `LEX` from the class average while retaining all positions in confusion counts. Saved checkpoints supply forward–backward marginals for confidence analysis, with predictions verified against the saved outputs. No retraining or test data is needed; tables and figures are exported to the run's `evaluation/` folder. Run it with the project virtual environment; it also uses pandas and IPython, as does the data-analysis notebook.

[baseline_stability.ipynb](baseline_stability.ipynb) launches three full baseline repetitions with distinct random seeds recorded in a persistent manifest. Run all cells with the project virtual environment to train, evaluate all eight metrics, and compare individual learning curves, means, sample standard deviations, threshold budgets, and AULC on shared budget intervals. Defaults match `random_100_full`; completed runs are reused, partial runs are preserved, and logs, timings, and comparisons are saved under `runs/random_100_three_seeds/`. Three seeds provide an initial estimate of sensitivity, rather than proof of stability.

Run the baseline tests with:

```sh
venv/bin/python -m unittest discover -s tests -v
```

## Evaluation metrics

Every epoch and each round's best checkpoint now report the following. Checkpoint
selection still uses grammatical accuracy. All labels refer to the existing
normalization, including the collapse of lexical translations to `LEX`.

| JSON field | Definition | Better |
| --- | --- | --- |
| `all_token_accuracy` | Exact correct labels / all morpheme tokens, including `LEX` | Higher |
| `accuracy` | Exact correct labels / gold non-`LEX` morpheme tokens | Higher |
| `macro_f1` | Mean per-label F1 over labels supported by the evaluation split, including `LEX` | Higher |
| `grammatical_macro_f1` | Mean per-label F1 over gold-supported grammatical labels | Higher |
| `ambiguous_accuracy` | Accuracy at positions with an ambiguous morpheme form, including `LEX` | Higher |
| `ambiguous_grammatical_accuracy` | Accuracy at ambiguous positions whose gold label is grammatical | Higher |
| `confidence_weighted_error` | Mean of `confidence * (predicted != gold)` across all positions | Lower |
| `grammatical_confidence_weighted_error` | Same error measure on gold grammatical positions | Lower |
| `brier_score` | Mean multiclass squared probability error, summed over labels (range 0–2) | Lower |
| `grammatical_brier_score` | Same Brier score on gold grammatical positions | Lower |

`per_label` contains precision, recall, F1 and support. A label's F1 is
`2 * TP / (gold_count + predicted_count)`. Grammatical precision includes false
positives on gold `LEX` positions. The macro-F1 label set stays fixed across
rounds because it comes from the fixed evaluation split, rather than the changing
model vocabulary. A supported label absent from training has F1 zero; its tokens
also count as accuracy errors. Empty evaluation subsets have JSON `null` scores
and zero support, rather than an invented accuracy of zero.

**Ambiguity.** A form is ambiguous if it has at least two distinct normalized
labels in the full training split. This fixed reference makes rounds comparable;
lexical meanings collapsed into the same `LEX` label do not create ambiguity.
The reference is used only for evaluation, never for vocabulary building,
training or acquisition scoring. It uses no dev/test annotations. Its forms are
saved in `results.json` and checkpoints as `evaluation_ambiguous_morphemes`
(`evaluation.ambiguous_morphemes` in results). When calling `evaluate()` directly,
pass the reference with `ambiguous_morphemes=...`; omission evaluates an empty
ambiguous subset.

**Confidence.** Forward/backward inference calculates the CRF token marginals
`P(y_t = label | entire input)`, including transitions and boundary scores.
Confidence is the marginal of the label assigned by Viterbi decoding; this need
not be the largest marginal. Padding never contributes. The prediction files
include aligned arrays `confidence`, `gold_probability`, `brier`, and `ambiguous`.
The `confidence` array can be thresholded to flag predictions for manual review;
this records probabilities but does not implement an acquisition strategy.

Confidence-weighted error implements the intended larger penalty for confident
mistakes, but should be interpreted alongside accuracy: low confidence everywhere
can reduce it. The Brier score also evaluates the full probability distribution:
`sum_k (p_k - 1[k == gold])**2`. An unseen gold label receives probability zero
while still contributing its gold indicator to this sum. CRF probabilities are
model confidence estimates; they are not guaranteed to be calibrated.

**Active learning curves.** In addition to the original plots, each run produces
`acquisition_metrics_selected_count.png` and
`acquisition_metrics_selected_morphemes.png`, covering the table's metrics except
all-label macro-F1. Each plots dev metrics at the checkpoint selected by
grammatical accuracy against cumulative utterance or morpheme count, including
the initial training set. These counts are annotation-cost proxies, not measured
human annotation time.

`results.json` contains `learning_curve_summary` for both budgets. For observed
budgets `b_0, ..., b_n`, trapezoidal AULC is
`sum_i (b_i - b_(i-1)) * (score_i + score_(i-1)) / 2`.
`normalized_area` divides this by `b_n - b_0`; it has the metric's original scale.
Areas cover only the observed interval, without extrapolating to zero budget.
One-round runs or metrics with any undefined round have `null` areas. Compare
strategies over the same budget interval with the same evaluation/ambiguity
reference; this is particularly important when strategies select different
utterance lengths. Loss curves retain their lower-is-better direction.

References:

- Ginn et al. (2023), [Findings of the SIGMORPHON 2023 Shared Task on Interlinear Glossing](https://aclanthology.org/2023.sigmorphon-1.20/): morpheme and word accuracy. Our grammatical-only accuracy and `LEX`-collapsed overall score are task-specific variants, not full lexical-gloss accuracy.
- Opitz and Burst (2019), [Macro F1 and Macro F1](https://arxiv.org/abs/1911.03347): specifies distinctions between macro-F1 definitions; here we average per-class F1.
- Brier (1950), [Verification of Forecasts Expressed in Terms of Probability](https://journals.ametsoc.org/view/journals/mwre/78/1/1520-0493_1950_078_0001_vofeit_2_0_co_2.xml): probability forecast scoring.
- Settles and Craven (2008), [An Analysis of Active Learning Strategies for Sequence Labeling Tasks](https://aclanthology.org/D08-1112/): learning curves and their area for comparing acquisition strategies. Our implementation uses the explicitly defined observed-budget, trapezoidal convention above.
