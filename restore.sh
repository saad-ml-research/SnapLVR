#!/usr/bin/env bash
# Set up an empty machine: packages, LanteRn code, released checkpoint and released Tetris data.
# Safe to run again; finished downloads are skipped.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${WORK:-/workspace}"
mkdir -p "$W/ckpt" "$W/data" "$W/runs" "$W/results/logs"
bash "$HERE/setup.sh"
[ -d "$W/LanteRn/.git" ] || git clone -q --branch v1.0.0 https://github.com/GuilhermeViveiros/LanteRn "$W/LanteRn" 2>/dev/null
echo "ok: LanteRn $(git -C "$W/LanteRn" rev-parse --short HEAD)"
W="$W" HF_HOME="$W/hf" python "$HERE/restore_files.py"
lim="$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || echo max)"
case "$lim" in max|"") echo "memory limit: none reported; machine total $(free -g | awk '/Mem:/{print $2}') GB";;
  *) echo "memory limit: $((lim / 1073741824)) GB";; esac
echo "restore finished"
