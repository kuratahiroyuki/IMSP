#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
infile=${1:-data_SCI_6m_eng.xlsx}
output=${2:-results}
n_rep=${N_REPEATS:-50}
bootstrap=${BOOTSTRAP_SAMPLES:-5000}
for preselect in both left right mean smaller larger; do
    python l1_l2_IMSP.py --input "$infile" --preselect "$preselect" --out_dir "$output/IMPS/$preselect" --n_time "$n_rep" --n_splits 3 --random_state 42 --bootstrap_samples "$bootstrap" --calibration_bins 10
done
for preselect in left right mean smaller larger; do
    python l2_TMS.py --input "$infile" --preselect "$preselect" --out_dir "$output/TMS/$preselect" --n_time "$n_rep" --n_splits 3 --random_state 42 --bootstrap_samples "$bootstrap" --calibration_bins 10
done
python l2_AIS.py --input "$infile" --out_dir "$output/AIS" --n_time "$n_rep" --n_splits 3 --random_state 42 --bootstrap_samples "$bootstrap" --calibration_bins 10
