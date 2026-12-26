#!/bin/bash
set -u
export PYTHONPATH=deps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for i in $(seq 1 100); do
 count=$(wc -l < phase6_panel_results.jsonl)
 if [ "$count" -eq 104 ]; then break; fi
 sleep 6
done
if [ "$(wc -l < phase6_panel_results.jsonl)" -ne 104 ]; then echo 'Expanded panel incomplete; no additional timed experiments started.'; exit 1; fi
python analyze_panels.py > panel_analysis_full.log || exit 1
python -u gurobi_strict_small.py > gurobi_strict_small.log 2>&1
echo "commercial_control_exit=$?"
python -u panel_upper_replay.py > panel_upper_replay.log 2>&1
echo "upper_replay_exit=$?"
python -u application_replay.py > application_replay.log 2>&1
echo "application_replay_exit=$?"
python -u proof_ledger.py 120 > proof_ledger.log 2>&1
echo "proof_ledger_exit=$?"
python -u verify_proof_ledger.py > proof_ledger_audit.log 2>&1
echo "proof_ledger_audit_exit=$?"
