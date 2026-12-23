#!/usr/bin/env bash
# Prints a run's progress: progress.sh NAME [rows]
cd "$(dirname "$0")/.."
grep -iE 'error' "runs/phase2/$1.out"
grep '^{' "runs/phase2/$1.out" | tail -n "${2:-8}" | .venv/bin/python -c "
import sys, json
for l in sys.stdin:
    r = json.loads(l)
    print(r['it'], r['min'], 'min | success', r['success'], 'wrong', r['wrong'], 'dropped', r['dropped'], 'timeout', r['timeout'], '| std', r['std'], '|', r['per_goal'], r.get('back', ''), '| 1st, 2nd, later turns', r.get('in_a_row', ''), 'tidy', r.get('tidy', ''))"
