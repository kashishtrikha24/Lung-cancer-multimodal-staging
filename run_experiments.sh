#!/usr/bin/env bash
# The old SYNTHETIC demo (CPU, about 1 to 1.5 hours). For real data use run_real_experiments.sh.
set -e
cd "$(dirname "$0")"
python3 generate_synthetic_data.py --n 3000 --seed 7 --out data/synthetic
DATA=data/synthetic/matr_synthetic.npz OUT=results_synthetic ./run_real_experiments.sh
