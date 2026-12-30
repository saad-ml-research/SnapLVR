#!/usr/bin/env bash
# 1. Tests nce_long on the released questions and on the authors' unseen shapes.
# 2. nce_read:  trains the model to answer from its own latents (label = the option those latents show).
# 3. nce_ctrl:  control, identical but without that term.
#   bash read_run.sh       progress: bash progress.sh nce_read       tests: /workspace/results/read_eval.txt
HERE="$(cd "$(dirname "$0")" && pwd)"
W=/workspace; INIT=$W/runs/nce_long/checkpoint-743; NEW=$W/data/tetris_ood/held_out/held_out.json
export PYTHONPATH=$W/LanteRn
if [ "$1" != "--inner" ]; then
  ls $INIT/*.safetensors > /dev/null 2>&1 || { echo "PROBLEM: no checkpoint at $INIT"; exit 1; }
  pgrep -f "read_run.sh --inner" > /dev/null && { echo "already started"; exit 1; }
  if [ ! -f "$NEW" ]; then
    (cd $W/LanteRn && python "$HERE/gen_compat.py" --output_dir $W/data/tetris_ood --held_out --color_intermediate --default_option_colors) > /tmp/ood.log 2>&1 \
      || { tail -n 15 /tmp/ood.log; exit 1; }
  fi
  nohup bash "$0" --inner > $W/runs/read_run.out 2>&1 &
  echo "started: tests, then nce_read, then nce_ctrl"
  exit 0
fi
cd $W/LanteRn || exit 1
mkdir -p $W/runs/nce_read $W/runs/nce_ctrl $W/results
while pgrep -f "probe_after.sh" > /dev/null || pgrep -f "^python[^ ]* [^ ]*(loop_train|probe).py" > /dev/null; do sleep 30; done
check() {  # checkpoint
  PALETTE=1 ONLY=own,snap,oracle TEST_JSON=$W/data/tetris_swap/eval.json bash "$HERE/run.sh" usable_eval.py "$1"   # colours swapped
  ONLY=own,snap,oracle TEST_JSON=$W/data/tetris/eval.json bash "$HERE/run.sh" usable_eval.py "$1"                   # released questions
  ONLY=own,oracle TEST_JSON=$NEW bash "$HERE/run.sh" usable_eval.py "$1"                                             # unseen shapes
}
check $INIT >> $W/results/read_eval.txt 2>&1
for r in nce_read:1 nce_ctrl:0; do
  n=${r%%:*}
  for size in "8 4" "4 8"; do  # smaller batches only if the first try runs out of GPU memory
    python "$HERE/loop_train.py" --out_dir $W/runs/$n --init $INIT --data_dir $W/data/tetris_rand --feed critic --lam 0 --beta 1 --tau 0.07 \
      --bank palette --gamma_own 100 --read_oracle 1 --read_own ${r##*:} --lr 5e-6 --warmup 0.05 --epochs 1.5 --max_train 7935 --latent_grad_scale 0.1 \
      --micro_bs ${size% *} --accum ${size#* } --offload on --eval_every 62 > $W/runs/$n/train.out 2>&1
    grep -qi "out of memory" $W/runs/$n/train.out || break
  done
  c=$(ls -d $W/runs/$n/checkpoint-* 2>/dev/null | tail -1)
  [ -n "$c" ] && check "$c" >> $W/results/read_eval.txt 2>&1
done
echo finished
