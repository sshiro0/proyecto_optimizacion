#!/usr/bin/env bash
#
# Corre los experimentos (todo de corrido).
set -uo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$RAIZ"

if [ -x "$RAIZ/_venv/bin/python" ]; then
    export PATH="$RAIZ/_venv/bin:$PATH"
fi

# -- EXPERIMENTO 1 --
echo "=== Experimento 1: ¿se llega al óptimo? ==="
for dataset in synthetic prostate diabetes parkinsons riboflavin; do
    if [ "$dataset" = "diabetes" ]; then
        python3 run_experiment.py --dataset "$dataset" --dataset-args interactions=true --k 3 --time-limit 300
    else
        python3 run_experiment.py --dataset "$dataset" --k 3 --time-limit 300
    fi
done

# -- EXPERIMENTO 2 --
echo "=== Experimento 2: ¿qué pasa con distintos tamaños de k? ==="
for dataset in synthetic prostate diabetes parkinsons riboflavin; do
  for k in 3 5 10 15; do
    if [ "$dataset" = "diabetes" ]; then
      python3 run_experiment.py --dataset "$dataset" --dataset-args interactions=true --k "$k" --time-limit 300
    else
      python3 run_experiment.py --dataset "$dataset" --k "$k" --time-limit 300
    fi
  done
done

# -- EXPERIMENTO 3a --
echo "=== Experimento 3a: sintético con n fijo y p creciente ==="
for p in 25 50 100 200 400 1000; do
  python3 run_experiment.py --dataset synthetic --n 40 --p "$p" --k 3 --time-limit 300
done

# -- EXPERIMENTO 3b --
echo "=== Experimento 3b: datasets reales P >> N (diabetes, riboflavin) ==="
for k in 1 2 3; do
  python3 run_experiment.py --dataset diabetes --dataset-args interactions=true --k "$k" --time-limit 120
  python3 run_experiment.py --dataset riboflavin --k "$k" --time-limit 120
done

# -- EXPERIMENTO 4 --
echo "=== Experimento 4: colinealidad (rho) ==="
for rho in 0.0 0.25 0.5 0.75 0.9; do
  python3 run_experiment.py --dataset synthetic --n 100 --p 75 --k 5 --k-true 5 --correlation "$rho" --time-limit 60
done
for n in 50 200; do
  python3 run_experiment.py --dataset synthetic --n "$n" --p 75 --k 5 --k-true 5 --correlation 0.9 --time-limit 60