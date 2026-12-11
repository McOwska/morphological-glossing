[README.md of the project was generated using the GPT-6.2 Sol through Codex]

# Morphology-Aware Active Learning for Interlinear Glossing

This project compares strategies for choosing which utterances to annotate
for low-resource grammatical glossing. It uses pre-segmented Nyangbo data
from the [SIGMORPHON 2023 Shared Task on Interlinear Glossing](https://aclanthology.org/2023.sigmorphon-1.20/).
The model uses 64-dimensional morpheme embeddings, a one-layer BiLSTM with
128 hidden units per direction, and a CRF output layer. The loader maps purely
lexical glosses to a shared `LEX` class.

## Setup

From the repository root, create a Python 3.10+ environment and install the
training dependencies.

```bash
python3 -m venv venv
venv/bin/python -m pip install -r requirements.txt
```

For the analysis notebooks, also install:

```bash
venv/bin/python -m pip install 'numpy>=2' pandas jupyterlab
```

Place the uncovered Track 2 Nyangbo files `nyb-train-track2-uncovered`,
`nyb-dev-track2-uncovered`, and `nyb-test-track2-uncovered` under
`data/raw_sigmorphon 2023glossingST main data_v2-Nyangbo/`. The project splits
contain 1,670 training, 263 development, and 263 test utterances. For alternate
training or development files, use `--train PATH` and `--dev PATH`. Git ignores
local data, run outputs, and generated figures.

## Reproduce the main experiment

The five strategies use the same initial sample of 50 utterances for each
seed. Each acquisition round adds 25 utterances without replacement. This
gives 19 training rounds per run, spanning 50 to 500 selected utterances. The
model trains from scratch on the cumulative labeled set at each round, using
Adam with a learning rate of 0.001, a batch size of 16, and 40 epochs. Each round
retains the checkpoint with the highest development grammatical accuracy.

```bash
for method in random entropy diversity contextual_morph_coverage_linear contextual_morph_coverage; do
  for seed in 42 123 456 789 1011; do
    venv/bin/python -m glossing.train \
      --strategy "$method" --seed "$seed" \
      --initial-size 50 --acquisition-size 25 --rounds 19 \
      --device cpu --threads 1 \
      --output "runs/report_reproduction/$method/seed_$seed" || exit 1
  done
done
```

Use a new output root for repeat runs. The training command checks that each
output directory is empty before writing. Run `venv/bin/python -m glossing.train
--help` for the supported options.

### Held-out evaluation

Evaluate the 500-utterance checkpoints after completing training. The
following command configures the [evaluation script](scripts/evaluate_final_test.py)
for the five methods and the output root above.

```bash
venv/bin/python - --seeds 42 123 456 789 1011 \
  --output runs/report_reproduction/final_test_500 <<'PY'
from scripts import evaluate_final_test as evaluator

evaluator.EXPERIMENT = evaluator.ROOT / "runs/report_reproduction"
evaluator.METHODS = (
    "random",
    "entropy",
    "diversity",
    "contextual_morph_coverage_linear",
    "contextual_morph_coverage",
)
evaluator.main()
PY
```

## Acquisition strategies

| Strategy name | Selection rule |
| --- | --- |
| `random` | Sample uniformly from the remaining pool. This is the baseline. |
| `entropy` | Select utterances with the highest mean morpheme-level entropy, computed from the CRF marginals. |
| `diversity` | Represent utterances with TF–IDF over morpheme forms and within-morpheme character 2–4-grams. Greedily select the utterance farthest from its nearest selected neighbor by cosine distance. |
| `morph_coverage` | Sum `log(1 + pool utterance count) / (1 + selected token count)` over distinct morpheme forms and divide by the square root of the number of forms. |
| `contextual_morph_coverage_linear` | Sum `pool utterance count / (1 + selected utterance count)` over distinct morpheme unigrams, bigrams, and trigrams, then divide by utterance length. |
| `contextual_morph_coverage` | Sum `log(1 + pool utterance count) / sqrt(1 + selected utterance count)` over the same features, then divide by the square root of utterance length. |
| `contextual_morph_coverage_full_length` | Use contextual coverage's feature scores and divide by full utterance length. |
| `weighted_contextual_morph_coverage` | Use contextual coverage with weights of 1, 0.5, and 0.25 for unigrams, bigrams, and trigrams. Features found in one pool utterance receive an additional factor of 0.25. |
| `weighted_contextual_morph_coverage_full_length` | Use the weighted contextual scores and divide by full utterance length. |

Contextual methods count each feature once per utterance. Pool counts stay
fixed within an acquisition batch. Selected-set counts update after each
pick. Utterance length is measured in morpheme tokens. The selectors operate
on the segmented inputs, and gold glosses become available after selection.

## Results and analysis

The main comparison uses selected utterances as the annotation budget.
Contextual coverage reached the highest development AULC for grammatical
accuracy (0.660) and grammatical macro-F1 (0.409). At 500 utterances,
linear contextual coverage achieved the highest mean test grammatical
accuracy (73.0%), and diversity achieved the highest test grammatical
macro-F1 (53.3 on a 0–100 scale) and overall accuracy (85.8%).

- [Report figures and tables](report_figures.ipynb) reads the archived runs
  under `runs/compare_step25_seed42/`. It shows development curves by
  utterance and morpheme budget, and compares the weighted variants with
  random sampling in a separate appendix analysis.
- [Multi-seed comparison](multi_seed_comparison.ipynb) summarizes development
  runs. For a fresh rerun, set `EXPERIMENT_ROOT`, `EXPORT_DIR`, `METHODS`, and
  `EXPECTED_SEEDS` in the first cell.
- [Single-run comparison](method_comparison.ipynb) compares selected saved
  runs and supports partial experiments.
- [Data analysis](data_analysis.ipynb) describes the training-set label
  normalization, class frequencies, and ambiguous morpheme forms.
- [Baseline evaluation](baseline_evaluation.ipynb) and
  [baseline stability](baseline_stability.ipynb) cover the earlier random
  sampling experiments.

Each training run writes `results.json` with its configuration, acquisition
order, and development metrics. The `round_*/` directories contain the selected
checkpoint, epoch metrics, and development predictions. Held-out evaluation
writes per-seed metrics, predictions, and summary CSV files under the requested
output path.

### Metrics

- **Grammatical accuracy** measures correct predictions at positions whose
  gold gloss is grammatical. **Overall accuracy** includes `LEX` positions.
- **Grammatical macro-F1** averages F1 over the grammatical labels present in
  the gold evaluation split. Predicting a grammatical label at a gold
  `LEX` position counts as a false positive for that label.
- **Normalized area under the learning curve (AULC)** is the trapezoidal area
  divided by the budget interval's width. Compare scores over a shared
  interval. The main table uses 50–500 utterances.
- **Pair coverage** counts distinct morpheme form–grammatical gloss pairs in
  the selected training set, excluding `LEX`. The notebook also reports mean
  morpheme tokens per selected utterance.

Saved runs also include ambiguous-form accuracy, confidence-weighted error,
Brier scores, and per-label metrics for exploratory analysis. The
development and test data use the same gold-based conventions above.

## Tests

```bash
venv/bin/python -m unittest discover -s tests -v
```

## AI assistance

Codex with GPT-6.1 Sol assisted with an earlier version of this README.
