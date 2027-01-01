#!/usr/bin/env bash
# nce_avg solves the questions without useful latents. Did it need our Stage 1 for that?
# direct: the same training as nce_avg, but started from the released model, which never saw Stage 1.
#   about 97%: the answer loss alone is enough.      far lower: Stage 1 taught the model something it uses without latents.
#   bash direct_run.sh     progress: bash progress.sh direct     tests: /workspace/results/direct_eval.txt
HERE="$(cd "$(dirname "$0")" && pwd)"
W=/workspace; INIT=$W/ckpt/lantern_tetris/checkpoint-0; R=$W/runs/direct; OUT=$W/results/direct_eval.txt
NEW=$W/data/tetris_ood/held_out/held_out.json
export PYTHONPATH=$W/LanteRn PALETTE=1
if [ "$1" != "--inner" ]; then
  ls $INIT/*.safetensors > /dev/null 2>&1 || { echo "PROBLEM: no checkpoint at $INIT"; exit 1; }
  pgrep -f "direct_run.sh --inner" > /dev/null && { echo "already started"; exit 1; }
  pgrep -f "^python[^ ]* [^ ]*loop_train.py" > /dev/null && { echo "PROBLEM: a training run is already active"; exit 1; }
  free=$(df -BG --output=avail $W | tail -1 | tr -dc 0-9)
  [ "$free" -lt 12 ] && { echo "PROBLEM: only ${free} GB free on $W, the checkpoint needs about 8"; exit 1; }
  mkdir -p $W/results $R
  nohup bash "$0" --inner > $W/runs/direct_run.out 2>&1 &
  echo "started: direct"
  exit 0
fi
cd $W/LanteRn || exit 1
: > $OUT
for size in "8 4" "4 8"; do  # smaller batches only if the first try runs out of GPU memory
  python "$HERE/loop_train.py" --out_dir $R --init $INIT --data_dir $W/data/tetris_rand --bank palette --read_oracle 1 --feed average --beta 0 --gamma 0 \
    --lr 5e-6 --warmup 0.05 --epochs 3 --max_train 7935 --micro_bs ${size% *} --accum ${size#* } --offload on --eval_every 62 > $R/train.out 2>&1
  grep -qi "out of memory" $R/train.out || break
done
CK=$(ls -d $R/checkpoint-* 2>/dev/null | tail -1)
[ -n "$CK" ] || { echo "PROBLEM: no checkpoint saved" >> $OUT; tail -n 15 $R/train.out >> $OUT; exit 1; }
for t in $W/data/tetris_swap/eval.json $W/data/tetris/eval.json $NEW; do
  ONLY=average,own,oracle TEST_JSON=$t bash "$HERE/run.sh" usable_eval.py $CK >> $OUT 2>&1
done
echo finished >> $OUT
