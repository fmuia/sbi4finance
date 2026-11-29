#!/bin/bash
# Full-scale repeat of the misspecification study (lab/plans/MISSPECIFICATION-PLAN.md).
#
# The reduced-scale runs used 64,000 surfaces and 100 to 300 epochs on two CPUs. This script repeats the
# three runs that carry the conclusions with the notebook's budget: 300,000 surfaces and 300 epochs.
#   A1-tutorial-full   the notebook recipe: c ~ U[0.5, 2], fixed noise bank, ZCA
#   A5-wide-c-full     log c ~ U[log 0.5, log 30], fresh noise, ZCA
#   D1-discrepancy-full  the structured discrepancy model, fresh noise and discrepancy draws, ZCA
# Each run is evaluated against the PyMC references already in the repository.
#
# Run from lab/ with the locked core-reference environment installed:
#   P=<payload directory outside Git> bash scripts/misspecification_full_scale.sh
# Optional: WORKERS (pricing processes, default 4), NICE (default 10), and for a smoke test
# TRAIN_ROWS, VALIDATION_ROWS, TEST_ROWS, EPOCHS and E (the evidence directory).
# The three trainings run in parallel, one CPU thread each; the script prints where the logs are.
set -euo pipefail
P=${P:?set P to a payload directory outside Git}
WORKERS=${WORKERS:-4}
NICE=${NICE:-10}
TRAIN_ROWS=${TRAIN_ROWS:-300000}
VALIDATION_ROWS=${VALIDATION_ROWS:-10000}
TEST_ROWS=${TEST_ROWS:-1000}
EPOCHS=${EPOCHS:-300}
E=${E:-evidence/pilot-results/2026-11-29/misspecification-full-scale}
A=evidence/pilot-results/2026-11-29/misspecification-ablation
D=evidence/pilot-results/2026-11-29/misspecification-discrepancy
export PYTHONPATH=$PWD
RUN="nice -n $NICE pixi run --locked -e core-reference python"
mkdir -p "$P/logs"
echo "logs: $P/logs"

if [ ! -f "$P/bank/bank.npz" ]; then
  $RUN scripts/misspecification_study.py bank --payload "$P/bank" --evidence $E --workers "$WORKERS" \
    --train-rows "$TRAIN_ROWS" --validation-rows "$VALIDATION_ROWS" --test-rows "$TEST_ROWS" > "$P/logs/bank.log" 2>&1
fi

$RUN scripts/misspecification_study.py train --arm A1-tutorial --tag=-full --epochs "$EPOCHS" \
  --payload "$P/bank" --evidence $E > "$P/logs/A1-train.log" 2>&1 &
$RUN scripts/misspecification_study.py train --arm A5-wide-c --tag=-full --epochs "$EPOCHS" \
  --payload "$P/bank" --evidence $E > "$P/logs/A5-train.log" 2>&1 &
$RUN scripts/misspecification_discrepancy.py train --tag=-full --epochs "$EPOCHS" \
  --ablation-payload "$P/bank" --payload "$P/discrepancy" --evidence $E > "$P/logs/D1-train.log" 2>&1 &
wait

$RUN scripts/misspecification_study.py evaluate --arm A1-tutorial --tag=-full --checkpoints best final \
  --payload "$P/bank" --evidence $E > "$P/logs/A1-evaluate.log" 2>&1 &
$RUN scripts/misspecification_study.py evaluate --arm A5-wide-c --tag=-full --checkpoints best final \
  --payload "$P/bank" --evidence $E --references $A/references > "$P/logs/A5-evaluate.log" 2>&1 &
$RUN scripts/misspecification_discrepancy.py evaluate --tag=-full --checkpoint best \
  --ablation-payload "$P/bank" --payload "$P/discrepancy" --evidence $E --references $D/references \
  > "$P/logs/D1-evaluate.log" 2>&1 &
wait
echo "done: see $E"
