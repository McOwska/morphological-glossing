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

Run the baseline tests with:

```sh
venv/bin/python -m unittest discover -s tests -v
```


[README.md of the project was generated using the GPT-6.1 Sol through Codex]
