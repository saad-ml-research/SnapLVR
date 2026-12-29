#!/usr/bin/env bash
# Shape or colour?  Gives every query shape another shape's colour and checks what the written latents follow.
#   bash swap_test.sh [checkpoint]
HERE="$(cd "$(dirname "$0")" && pwd)"
CKPT="${1:-/workspace/runs/nce_anchor/checkpoint-156}"
OUT=/workspace/data/tetris_swap
ls "$CKPT"/*.safetensors > /dev/null 2>&1 || { echo "PROBLEM: no checkpoint at $CKPT"; ls /workspace /workspace/runs; exit 1; }
echo "ok: checkpoint found"
bash "$HERE/setup.sh" || exit 1
if [ ! -f "$OUT/eval.json" ]; then
  (cd /workspace/LanteRn && PYTHONPATH=/workspace/LanteRn python "$HERE/gen_compat.py" --output_dir "$OUT" \
    --color_intermediate --default_option_colors --swap_colors --max_train_samples 1) > /tmp/swap.log 2>&1 \
    || { tail -n 15 /tmp/swap.log; exit 1; }
fi
echo "ok: colour-swapped questions ready"
ONLY=own,snap,oracle TEST_JSON="$OUT/eval.json" bash "$HERE/run.sh" usable_eval.py "$CKPT"
