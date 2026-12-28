#!/usr/bin/env bash
# Run one of the scripts in this repo against the LanteRn checkout.
#   bash run.sh ood_eval.py [args...]
# Full output goes to /workspace/results/logs/<script>.log; result lines are shown as they come.
HERE="$(cd "$(dirname "$0")" && pwd)"
LANTERN="${LANTERN:-/workspace/LanteRn}"
NAME="$(basename "$1" .py)"
LOG="${RESULTS:-/workspace/results}/logs/${NAME}.log"
mkdir -p "$(dirname "$LOG")"
cd "$LANTERN" || exit 1
PYTHONPATH="$LANTERN" python -u "$HERE/$1" "${@:2}" 2>&1 | tee "$LOG" \
  | grep --line-buffered -E '^\{|^(bank|dictionary|saved|latents done|released|regen|held_out|record)|^[0-9]+ of [0-9]+ '
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then
  echo "FAILED (exit $rc). Last lines of $LOG:"
  tail -n 20 "$LOG"
fi
exit "$rc"
