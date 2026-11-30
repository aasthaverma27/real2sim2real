#!/bin/bash
# scripted full episodes, pinch + upright task, one line per seed
cd "$(dirname "$0")/.."
for s in "$@"; do
  out=$(PYTHONPATH=$PWD MUJOCO_GL=egl G1SHOE_TASK=upright G1SHOE_LAYOUT=along timeout 1500 .venv/bin/python -u dev/scripted.py $s 2>&1 | grep -v "EGLError\|^  File\|^    \|^Exception\|^Traceback")
  v=$(echo "$out" | grep "^VERDICT" | cut -c1-400)
  f=$(echo "$out" | grep '"ok": false' | head -1 | cut -c1-220)
  echo "seed $s | ${v:-NO VERDICT} | first failure: ${f:-none}"
  cp -r runs/scripted_$s runs/sweep_up_$s 2>/dev/null
done
echo SWEEP_DONE
