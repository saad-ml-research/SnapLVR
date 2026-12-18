#!/usr/bin/env bash
# Start a training run in the background:  bash train.sh <run_name> [loop_train.py arguments...]
# Output goes to /workspace/runs/<run_name>/train.out; check it with  bash progress.sh <run_name>
HERE="$(cd "$(dirname "$0")" && pwd)"
LANTERN="${LANTERN:-/workspace/LanteRn}"
RUN="/workspace/runs/$1"
mkdir -p "$RUN"
cd "$LANTERN" || exit 1
PYTHONPATH="$LANTERN" nohup python "$HERE/loop_train.py" --out_dir "$RUN" "${@:2}" > "$RUN/train.out" 2>&1 &
echo "started $1 (pid $!), log: $RUN/train.out"
