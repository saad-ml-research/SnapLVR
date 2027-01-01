#!/usr/bin/env bash
# Is there a task where latents have room to help?  Two 3-D rotations in a row, both runs from the released model.
#   two_avg     average latents in every slot: the best it does from the picture and the text
#   two_oracle  perfect latents in every slot: the best it could do with latents
# A large gap between the two means latents can help here.
#   bash two_run.sh     waits for a run that is still active.     progress: bash progress.sh two_avg   (then two_oracle)
HERE="$(cd "$(dirname "$0")" && pwd)"
W=/workspace; INIT=$W/ckpt/lantern_tetris/checkpoint-0; D=$W/data/rot3d_two
export PYTHONPATH=$W/LanteRn
if [ "$1" != "--inner" ]; then
  ls $INIT/*.safetensors > /dev/null 2>&1 || { echo "PROBLEM: no checkpoint at $INIT"; exit 1; }
  pgrep -f "two_run.sh --inner" > /dev/null && { echo "already started"; exit 1; }
  free=$(df -BG --output=avail $W | tail -1 | tr -dc 0-9)
  [ "$free" -lt 28 ] && { echo "PROBLEM: only ${free} GB free on $W, 28 needed"; exit 1; }
  nohup bash "$0" --inner > $W/runs/two_run.out 2>&1 &
  echo "lined up: makes the 3-D questions, waits for the active run, then two_avg and two_oracle"
  exit 0
fi
[ -f $D/held_out/held_out.json ] || (cd $HERE/rot3d && python gen_rot3d_two.py --output_dir $D) || exit 1
while pgrep -f "direct_run.sh --inner|swap_train.sh --inner" > /dev/null || pgrep -f "^python[^ ]* [^ ]*(loop_train|usable_eval).py" > /dev/null; do sleep 30; done
cd $W/LanteRn || exit 1
for r in two_avg:average two_oracle:oracle; do
  n=${r%%:*}; mkdir -p $W/runs/$n
  for size in "8 4" "4 8"; do  # smaller batches only if the first try runs out of GPU memory
    python "$HERE/loop_train.py" --out_dir $W/runs/$n --init $INIT --data_dir $D --feed ${r##*:} --bank data --beta 0 --gamma 0 --read_oracle 1 \
      --lr 5e-6 --warmup 0.05 --epochs 3 --max_train 7935 --micro_bs ${size% *} --accum ${size#* } --offload on --n_eval 417 --eval_every 124 \
      --eval_extra $D/held_out/held_out.json > $W/runs/$n/train.out 2>&1
    grep -qi "out of memory" $W/runs/$n/train.out || break
  done
done
echo finished
