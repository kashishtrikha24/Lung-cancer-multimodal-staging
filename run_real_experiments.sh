#!/usr/bin/env bash
# All experiments on the REAL data. Run prepare_real_data.py first (see README), so data/real/matr_real.npz exists.
set -e
cd "$(dirname "$0")"
DATA=${DATA:-data/real/matr_real.npz}
OUT=${OUT:-results}
T="python3 -m matr.train --data $DATA --out $OUT"
$T --name matr_all5_gated --save_models                     # main model (RQ1, RQ2)
for M in CT PET WSI GEN CL; do $T --name single_$M --modalities $M; done
$T --name all5_early_fusion --fusion early
$T --name all5_late_fusion  --fusion late
$T --name matr_all5_gated_4class --classes 4
$T --name all5_2class --classes 2                      # early (I-II) vs advanced (III-IV)
$T --name all5_f1 --select f1                           # pick best epoch by validation macro-F1
for F in 0.25 0.5; do $T --name learning_curve_$F --train_frac $F; done
python3 -m matr.explain --run $OUT/matr_all5_gated --data $DATA
python3 -m matr.report --results $OUT
