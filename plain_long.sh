#!/usr/bin/env bash
# Where does learning from the answer alone level off?  Continues plain_avg (56% and rising) for twice its length,
# with a fresh learning-rate schedule: 1,487 more updates, 3,285 in total, against 1,798 for nce_avg.
#   bash plain_long.sh     waits for stage1_ctrl.sh.    progress: bash progress.sh plain_long    tests: /workspace/results/plain_long_eval.txt
HERE="$(cd "$(dirname "$0")" && pwd)"
W=/workspace; INIT=$W/runs/plain_avg/checkpoint-743; R=$W/runs/plain_long; OUT=$W/results/plain_long_eval.txt
NEW=$W/data/tetris_ood/held_out/held_out.json
export PYTHONPATH=$W/LanteRn PALETTE=1
if [ "$1" != "--inner" ]; then
  ls $INIT/*.safetensors > /dev/null 2>&1 || { echo "PROBLEM: no checkpoint at $INIT"; exit 1; }
  pgrep -f "plain_long.sh --inner" > /dev/null && { echo "already started"; exit 1; }
  free=$(df -BG --output=avail $W | tail -1 | tr -dc 0-9)
  [ "$free" -lt 12 ] && { echo "PROBLEM: only ${free} GB free on $W, 12 needed"; exit 1; }
  mkdir -p $R
  nohup bash "$0" --inner > $W/runs/plain_long.out 2>&1 &
  echo "lined up: plain_long"
  exit 0
fi
while pgrep -f "stage1_ctrl.sh --inner" > /dev/null || pgrep -f "^python[^ ]* [^ ]*(loop_train|usable_eval).py" > /dev/null; do sleep 20; done
cd $W/LanteRn || exit 1
: > $OUT
for size in "8 4" "4 8"; do  # smaller batches only if the first try runs out of GPU memory
  python "$HERE/loop_train.py" --out_dir $R --init $INIT --data_dir $W/data/tetris_rand --feed average --bank palette --beta 0 --gamma 0 --read_oracle 1 \
    --lr 5e-6 --warmup 0.05 --epochs 6 --seed 1 --max_train 7935 --micro_bs ${size% *} --accum ${size#* } --offload on --eval_every 62 > $R/train.out 2>&1
  grep -qi "out of memory" $R/train.out || break
done
CK=$(ls -d $R/checkpoint-* 2>/dev/null | tail -1)
[ -n "$CK" ] || { echo "PROBLEM: no checkpoint saved" >> $OUT; tail -n 15 $R/train.out >> $OUT; exit 1; }
for t in $W/data/tetris_swap/eval.json $W/data/tetris/eval.json $NEW; do
  ONLY=average,own,oracle TEST_JSON=$t bash "$HERE/run.sh" usable_eval.py $CK >> $OUT 2>&1
done
echo finished >> $OUT
