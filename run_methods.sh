#!/usr/bin/env bash
# Run selection methods with identical training settings, one process at a time.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    cat <<'HELP'
Usage: bash run_methods.sh [options]

Runs random, entropy, diversity, and morph_coverage sequentially.
Paths are relative to the repository root unless absolute.

Experiment options:
  --step-size N          Utterances acquired per round (default: 100)
  --acquisition-size N   Alias for --step-size
  --initial-size N       Initial random sample (default: same as step size)
  --rounds N             Total rounds, including initial training (default: 5)
  --seed N               One shared seed (default: 42)
  --seeds "42 123 456"    Repeat every method for each listed seed
  --methods "random entropy diversity morph_coverage"
                        Choose methods; default is all four
  --output-root PATH    Parent directory (default: runs/selection_step_N)
  --python PATH         Python executable (default: project venv/bin/python)
  --dry-run             Print commands without starting training or writing files
  -h, --help            Show this help

Training options passed through to glossing.train:
  --epochs N, --batch-size N, --embedding-dim N, --hidden-size N,
  --learning-rate FLOAT, --device cpu|cuda, --threads N,
  --train PATH, --dev PATH

Each output is OUTPUT_ROOT/METHOD/seed_N. Nonempty output directories cause
an error before any training starts; choose a new output root to rerun.
The step size measures utterances, not morphemes. Training stops early if the
pool is exhausted. Other training defaults come from glossing.train.

Example:
  bash run_methods.sh --step-size 50 --initial-size 50 --rounds 10 \
    --epochs 40 --seeds "42 123 456" --output-root runs/compare_step50
HELP
}

fail() { printf 'Error: %s\n' "$*" >&2; exit 2; }
require_value() { [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "$1 requires a value"; }

STEP_SIZE=100
INITIAL_SIZE=""
ROUNDS=5
SEEDS=(42)
METHODS=(contextual_morph_coverage)
OUTPUT_ROOT=""
PYTHON="$PROJECT_ROOT/venv/bin/python"
DRY_RUN=false
TRAIN_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) DRY_RUN=true; shift ;;
        --step-size|--acquisition-size)
            require_value "$@"; STEP_SIZE="$2"; shift 2 ;;
        --initial-size) require_value "$@"; INITIAL_SIZE="$2"; shift 2 ;;
        --rounds) require_value "$@"; ROUNDS="$2"; shift 2 ;;
        --seed) require_value "$@"; SEEDS=("$2"); shift 2 ;;
        --seeds) require_value "$@"; read -r -a SEEDS <<< "$2"; shift 2 ;;
        --methods) require_value "$@"; read -r -a METHODS <<< "$2"; shift 2 ;;
        --output-root) require_value "$@"; OUTPUT_ROOT="$2"; shift 2 ;;
        --python) require_value "$@"; PYTHON="$2"; shift 2 ;;
        --epochs|--batch-size|--embedding-dim|--hidden-size|--learning-rate|--device|--threads|--train|--dev)
            require_value "$@"; TRAIN_ARGS+=("$1" "$2"); shift 2 ;;
        *) fail "Unknown option: $1 (see --help)" ;;
    esac
done

INITIAL_SIZE="${INITIAL_SIZE:-$STEP_SIZE}"
OUTPUT_ROOT="${OUTPUT_ROOT:-runs/selection_step_$STEP_SIZE}"
for value in "$STEP_SIZE" "$INITIAL_SIZE" "$ROUNDS"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || fail "Step size, initial size, and rounds must be positive integers"
done
[[ ${#METHODS[@]} -gt 0 && ${#SEEDS[@]} -gt 0 ]] || fail "Supply at least one method and seed"
seen=" "
for method in "${METHODS[@]}"; do
    case "$method" in random|entropy|diversity|morph_coverage|contextual_morph_coverage|weighted_contextual_morph_coverage) ;; *) fail "Unknown method: $method" ;; esac
    [[ "$seen" != *" $method "* ]] || fail "Duplicate method: $method"
    seen+="$method "
done
seen=" "
for seed in "${SEEDS[@]}"; do
    [[ "$seed" =~ ^(0|[1-9][0-9]*)$ ]] || fail "Seeds must be nonnegative integers: $seed"
    [[ "$seen" != *" $seed "* ]] || fail "Duplicate seed: $seed"
    seen+="$seed "
done

cd -- "$PROJECT_ROOT"
command -v "$PYTHON" >/dev/null 2>&1 || fail "Python executable not found: $PYTHON"
# Preflight every destination so a later collision does not leave a partial suite.
for method in "${METHODS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        destination="$OUTPUT_ROOT/$method/seed_$seed"
        [[ ! -e "$destination" || -d "$destination" ]] || fail "Output exists and is not a directory: $destination"
        if [[ -d "$destination" && -n "$(find "$destination" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
            fail "Output directory is nonempty: $destination. Choose a new --output-root."
        fi
    done
done

for method in "${METHODS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        destination="$OUTPUT_ROOT/$method/seed_$seed"
        command_args=("$PYTHON" -m glossing.train
            --strategy "$method" --initial-size "$INITIAL_SIZE"
            --acquisition-size "$STEP_SIZE" --rounds "$ROUNDS"
            --seed "$seed" --output "$destination")
        # Bash 3.2 (the macOS default) needs a guard for empty arrays with nounset.
        if [[ ${#TRAIN_ARGS[@]} -gt 0 ]]; then
            command_args+=("${TRAIN_ARGS[@]}")
        fi
        printf '\nMethod: %s | seed: %s | output: %s\n' "$method" "$seed" "$destination"
        printf ' %q' "${command_args[@]}"
        printf '\n'
        if [[ "$DRY_RUN" == false ]]; then
            "${command_args[@]}"
        fi
    done
done
