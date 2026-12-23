#!/usr/bin/env bash
# Scores a running training run every 15 minutes: single turns (Gate 2 test) and whole scrambles without resets.
# The policy that solves most scrambles of 1, 2 and 3 moves is kept as gate_best.pt. Usage: score_loop.sh NAME [rounds]
cd "$(dirname "$0")/.."
unset PYTHONPATH
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
run="runs/phase2/$1_s0"; rounds="${2:-99}"; best=-1
running() { pgrep -f "train_ppo.py configs/ppo_$1.yaml" > /dev/null; }
sleep 60
for n in $(seq "$rounds"); do
  running "$1" || break
  for _ in $(seq 84); do sleep 10; running "$1" || break; done
  cp "$run/latest.pt" "$run/gate_$n.pt"
  .venv/bin/python expert/eval_expert.py "$run/gate_$n.pt" --n 1000 --workers 6 > /dev/null
  .venv/bin/python expert/solve.py "$run/gate_$n.pt" --depths 1 2 3 --n 60 --workers 6 > "$run/gate_$n.solve.txt"
  solved=$(awk -F'[|%]' 'NR>1{s+=$2} END{print s/3}' "$run/gate_$n.solve.txt")
  { echo "$(date +%H:%M) round $n: scrambles of 1, 2, 3 moves solved $solved% on average"
    .venv/bin/python -c "
import json; r = json.load(open('$run/gate_$n.eval.json'))
print('  single turns', r['success'], {k: v['rate'] for k, v in r['per_move'].items()})"
    sed 's/^/  /' "$run/gate_$n.solve.txt"; } >> "$run/gate.log"
  if awk "BEGIN{exit !($solved > $best)}"; then best=$solved; cp "$run/gate_$n.pt" "$run/gate_best.pt"; fi
done
cat "$run/gate.log"
