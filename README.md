[README.md of the project was generated using the GPT-6.1 Sol through Codex]

# Morphological Glossing

A morpheme-only baseline for grammatical glossing of Nyangbo data from SIGMORPHON 2023, with configurable data acquisition and retraining.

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

## Acquisition strategies

Run all four strategies sequentially with shared settings using `bash run_methods.sh`:

```sh
bash run_methods.sh --step-size 50 --initial-size 50 --rounds 10 \
  --epochs 40 --seeds "42 123 456" --output-root runs/compare_step50
```

Each run is saved under `OUTPUT_ROOT/METHOD/seed_N`. The initial size defaults to the step size; both count utterances. Use `--methods "random entropy"` to run a subset and `--dry-run` to preview commands without starting training. Additional model, dataset, and training options are listed by `bash run_methods.sh --help`. The script stops on failure and checks all output destinations before starting, refusing to overwrite nonempty run directories. Paths are resolved relative to the repository root.

Choose a strategy with `--strategy random|entropy|diversity|morph_coverage`:

- `random` (default): sample utterances uniformly without replacement.
- `entropy`: select the highest mean morpheme-level entropy, using exact CRF marginals including transitions. Averaging avoids automatically favoring longer utterances. Based on [Settles & Craven (2008)](https://aclanthology.org/D08-1112/).
- `diversity`: represent utterances with TF–IDF over morpheme types and within-morpheme character 2–4-grams. Greedily choose the utterance farthest from its nearest annotated or newly acquired example, using cosine distance. Adapts the core-set idea of [Sener & Savarese (2018)](https://arxiv.org/abs/1708.00489) to surface features; unseen forms remain distinguishable despite sharing the model's `<UNK>` embedding.
- `morph_coverage`: a custom morphology-aware heuristic. Each distinct morpheme receives `log(1 + pool document frequency) / (1 + annotated token count)`; average these weights per utterance. This favors forms useful across multiple pool utterances that have little annotated coverage. Update annotated counts after each choice to reduce batch repetition. Ambiguity weighting is left for a later extension.
- `contextual_morph_coverage`: covers morpheme unigrams, bigrams, and trigrams, weighting features by pool frequency and existing annotated coverage.
- `weighted_contextual_morph_coverage`: the same contextual selector with weights 1.0, 0.5, and 0.25 for unigrams, bigrams, and trigrams, respectively; features appearing in only one remaining-pool utterance receive an additional 0.25 multiplier. Pool frequencies are recalculated each acquisition round. This is an experimental heuristic and uses no pool labels.

All strategies start with the same random sample for a given seed. Later rounds use only remaining-pool inputs and previously selected inputs for acquisition; no pool gold labels, dev labels, or evaluation ambiguity statistics are passed to the selectors. Diversity fits TF–IDF on selected inputs plus remaining-pool inputs. Pool document frequencies for morphology coverage are fixed for each round. Ties use the seeded RNG.

For example, run entropy acquisition with:

```sh
venv/bin/python -m glossing.train \
  --strategy entropy --initial-size 100 --acquisition-size 100 --rounds 5 \
  --seed 42 --output runs/entropy_five_rounds
```

Compare strategies over several seeds and both utterance and morpheme annotation budgets. Uncertainty covers only labels learned so far; it cannot directly measure uncertainty over unseen gloss classes. Morphology coverage uses surface forms and does not infer affix roles or recover word/clitic boundaries discarded by the reader.

## Results

The output folder contains:

- `results.json`: configuration, selected examples, and metrics across rounds.
- `acquisition_curve.png`: dev accuracy versus selected utterances at each round's best checkpoint.
- `learning_curves.png`: epoch curves for loss and both dev accuracies, colored by round.
- `round_*/`: checkpoint (`best.pt`), epoch metrics (`metrics.json`), predictions (`dev_predictions.json`), and a round-specific plot (`training.png`).

Plots update automatically after each round. Add future acquisition strategies in `glossing/selection.py`.

## Analysis and tests

[multi_seed_comparison.ipynb](multi_seed_comparison.ipynb) evaluates completed experiments produced by `run_methods.sh`. Set `EXPERIMENT_ROOT` in its first cell, optionally specify the expected seeds, and run all cells after training finishes. It requires every requested method/seed run to be complete, then reports matched-seed means and sample SDs, curves on utterance and morpheme budgets, equal-budget tables, shared-interval AULC, target-accuracy budgets, and paired seed-level statistical tests with Holm correction. Outputs go to the experiment's `comparison/` directory. With three seeds the smallest two-sided exact sign-flip p-value is 0.25, so the repetitions describe variability but cannot establish significance at 0.05 using that test.

[method_comparison.ipynb](method_comparison.ipynb) compares saved acquisition runs without retraining. Configure run paths in its first cell, then run all cells with the project virtual environment. It plots dev metrics against both utterance and morpheme budgets, compares equal-budget scores, shared-interval AULC, target-accuracy budgets, and epoch curves. It supports partial runs and reconstructs missing legacy metrics from saved checkpoints. CSV tables, PNG plots, and reconstruction caches go to the configured comparison output directory; original runs are left untouched. Statistical sections add utterance-paired randomization tests, paired bootstrap 95% confidence intervals, and Holm-adjusted p-values at one shared budget. Matched multi-seed runs also support paired normalized-AULC tests; one-seed comparisons withhold seed-level p-values. Dev-set inference is explicitly exploratory.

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
