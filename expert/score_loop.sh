#!/usr/bin/env bash
# Scores a running training run on the Gate 2 test every 15 minutes and keeps the best policy as gate_best.pt.
# Usage: score_loop.sh NAME [target]   Stops when the score reaches the target (default 0.80) or training ends.
cd "$(dirname "$0")/.."
unset PYTHONPATH
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
run="runs/phase2/$1_s0"; target="${2:-0.80}"; best=0; n=0
running() { pgrep -f "train_ppo.py configs/ppo_$1.yaml" > /dev/null; }
sleep 60
while running "$1"; do
  for _ in $(seq 84); do sleep 10; running "$1" || break; done
  n=$((n + 1)); cp "$run/latest.pt" "$run/gate_$n.pt"
  .venv/bin/python expert/eval_expert.py "$run/gate_$n.pt" --n 1000 --workers 6 > /dev/null
  score=$(.venv/bin/python -c "
import json; r = json.load(open('$run/gate_$n.eval.json'))
print(r['success']); print('$(date +%H:%M)', 'score', r['success'], {k: v['rate'] for k, v in r['per_move'].items()}, file=open('$run/gate.log', 'a'))")
  if awk "BEGIN{exit !($score > $best)}"; then best=$score; cp "$run/gate_$n.pt" "$run/gate_best.pt"; fi
  awk "BEGIN{exit !($score >= $target)}" && break
done
cat "$run/gate.log"
