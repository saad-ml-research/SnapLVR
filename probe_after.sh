#!/usr/bin/env bash
# Runs probe.py on the released model, nce_anchor and the last nce_long checkpoint once the long run has finished.
#   nohup bash probe_after.sh > /dev/null 2>&1 &      result: /workspace/results/probe.txt
HERE="$(cd "$(dirname "$0")" && pwd)"; W=/workspace
while pgrep -f "long_run.sh --inner" > /dev/null || pgrep -f "^python[^ ]* [^ ]*loop_train.py" > /dev/null; do sleep 30; done
LAST=$(ls -d $W/runs/nce_long/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
for c in $W/ckpt/lantern_tetris/checkpoint-0 $W/runs/nce_anchor/checkpoint-156 $LAST; do
  bash "$HERE/run.sh" probe.py "$c"
done > $W/results/probe.txt 2>&1
echo finished >> $W/results/probe.txt
