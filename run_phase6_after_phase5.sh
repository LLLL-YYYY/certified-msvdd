#!/bin/bash
set -euo pipefail
export PYTHONPATH=deps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# Wait until all 124 original comparison rows are flushed. No concurrent timing.
for i in $(seq 1 40); do
  count=$(wc -l < phase5_panel_results.jsonl)
  if [ "$count" -eq 124 ]; then break; fi
  sleep 6
done
if [ "$(wc -l < phase5_panel_results.jsonl)" -ne 124 ]; then echo "Phase05 not complete; do not start next timed panel"; exit 1; fi
python analyze_panels.py > panel_analysis_A_B_C.log
python -u certified_capacity.py > certified_capacity_oracle.log 2>&1
python -u kernel_general_oracle.py > kernel_general_oracle.log 2>&1
python -u general_padded_oracle.py > general_padded_oracle.log 2>&1
python -u general_padding_node_oracle.py > general_padding_node_oracle.log 2>&1
python -u fresh_padded.py > fresh_padded_ablation.log 2>&1
python -u phase6_panel.py D E F G > phase6_panel.log 2>&1
python analyze_panels.py > panel_analysis_full.log
