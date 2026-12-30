#!/usr/bin/env bash
# Does nce_read answer from its latents, or from the picture and the text alone?
# 1. Same questions, but with empty, average or wrong latents in the slots (nce_read and nce_ctrl).
# 2. Free generation: the model writes the whole reply itself (nce_read).
# 3. nce_blank: same start, questions, answer loss and length as nce_ctrl, but the slots stay empty during training.
#    If this run scores as well as nce_read, the latents are not needed.
#   bash use_test.sh       tests: /workspace/results/use_test.txt       progress: bash progress.sh nce_blank
HERE="$(cd "$(dirname "$0")" && pwd)"
W=/workspace; INIT=$W/runs/nce_long/checkpoint-743; READ=$W/runs/nce_read/checkpoint-371; CTRL=$W/runs/nce_ctrl/checkpoint-371
NEW=$W/data/tetris_ood/held_out/held_out.json; OUT=$W/results/use_test.txt
export PYTHONPATH=$W/LanteRn
if [ "$1" != "--inner" ]; then
  for c in $INIT $READ $CTRL; do ls $c/*.safetensors > /dev/null 2>&1 || { echo "PROBLEM: no checkpoint at $c"; exit 1; }; done
  pgrep -f "use_test.sh --inner" > /dev/null && { echo "already started"; exit 1; }
  free=$(df -BG --output=avail $W | tail -1 | tr -dc 0-9)
  [ "$free" -lt 12 ] && { echo "PROBLEM: only ${free} GB free on $W, the new checkpoint needs about 8"; exit 1; }
  mkdir -p $W/results $W/runs/nce_blank
  nohup bash "$0" --inner > $W/runs/use_test.out 2>&1 &
  echo "started: wrong-latent tests, free generation, then nce_blank"
  exit 0
fi
cd $W/LanteRn || exit 1
: > $OUT
SETS=own,oracle,zeros,average,other_question,own_other,other_rotation
for c in $READ $CTRL; do
  PALETTE=1 ONLY=$SETS TEST_JSON=$W/data/tetris_swap/eval.json bash "$HERE/run.sh" usable_eval.py $c >> $OUT 2>&1
  ONLY=$SETS TEST_JSON=$W/data/tetris/eval.json bash "$HERE/run.sh" usable_eval.py $c >> $OUT 2>&1
done
for d in tetris_swap tetris; do
  echo "free generation, nce_read, $d" >> $OUT
  python "$HERE/eval_gap.py" --ckpt $READ --data_dir $W/data/$d --out $W/results/gap_read_$d.json > $W/results/gap_read_$d.log 2>&1
  tail -n 7 $W/results/gap_read_$d.log >> $OUT
done
R=$W/runs/nce_blank
for size in "8 4" "4 8"; do  # smaller batches only if the first try runs out of GPU memory
  python "$HERE/loop_train.py" --out_dir $R --init $INIT --data_dir $W/data/tetris_rand --feed zeros --gamma 0 --beta 0 --read_oracle 1 \
    --lr 5e-6 --warmup 0.05 --epochs 1.5 --max_train 7935 --micro_bs ${size% *} --accum ${size#* } --offload on --eval_every 62 > $R/train.out 2>&1
  grep -qi "out of memory" $R/train.out || break
done
c=$(ls -d $R/checkpoint-* 2>/dev/null | tail -1)
[ -z "$c" ] && { echo "PROBLEM: nce_blank did not save a checkpoint" >> $OUT; tail -n 15 $R/train.out >> $OUT; exit 1; }
PALETTE=1 ONLY=zeros,own,oracle TEST_JSON=$W/data/tetris_swap/eval.json bash "$HERE/run.sh" usable_eval.py $c >> $OUT 2>&1
ONLY=zeros,own,oracle TEST_JSON=$W/data/tetris/eval.json bash "$HERE/run.sh" usable_eval.py $c >> $OUT 2>&1
ONLY=zeros,own,oracle TEST_JSON=$NEW bash "$HERE/run.sh" usable_eval.py $c >> $OUT 2>&1
echo finished >> $OUT
