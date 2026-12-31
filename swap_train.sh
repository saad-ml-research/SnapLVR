#!/usr/bin/env bash
# Closing the shortcut from picture and text to the answer.
# 1. nce_swap: nce_read plus oracle latents of a rotation the text does not state; the label is what those latents show.
#    Answering from the picture and the text is wrong there, so the model has to read its latents.
# 2. nce_avg:  the best a model does without useful latents. Average latents in every slot, only the answer loss,
#    twice as long as nce_read.
#   bash swap_train.sh     tests: /workspace/results/swap_eval.txt     progress: bash progress.sh nce_swap   (then nce_avg)
HERE="$(cd "$(dirname "$0")" && pwd)"
W=/workspace; INIT=$W/runs/nce_long/checkpoint-743; NEW=$W/data/tetris_ood/held_out/held_out.json; OUT=$W/results/swap_eval.txt
export PYTHONPATH=$W/LanteRn PALETTE=1
if [ "$1" != "--inner" ]; then
  ls $INIT/*.safetensors > /dev/null 2>&1 || { echo "PROBLEM: no checkpoint at $INIT"; exit 1; }
  pgrep -f "swap_train.sh --inner" > /dev/null && { echo "already started"; exit 1; }
  pgrep -f "use_test.sh --inner" > /dev/null && { echo "PROBLEM: use_test.sh is still running"; exit 1; }
  free=$(df -BG --output=avail $W | tail -1 | tr -dc 0-9)
  [ "$free" -lt 20 ] && { echo "PROBLEM: only ${free} GB free on $W, the two checkpoints need about 16"; exit 1; }
  mkdir -p $W/results
  nohup bash "$0" --inner > $W/runs/swap_train.out 2>&1 &
  echo "started: a short test of nce_long, then nce_swap, then nce_avg"
  exit 0
fi
cd $W/LanteRn || exit 1
: > $OUT
check() {  # checkpoint, lines
  for t in $W/data/tetris_swap/eval.json $W/data/tetris/eval.json $NEW; do
    ONLY=$2 TEST_JSON=$t bash "$HERE/run.sh" usable_eval.py "$1" >> $OUT 2>&1
  done
}
train() {  # name, then the options of this run
  local n=$1; shift
  mkdir -p $W/runs/$n
  for size in "8 4" "4 8"; do  # smaller batches only if the first try runs out of GPU memory
    python "$HERE/loop_train.py" --out_dir $W/runs/$n --init $INIT --data_dir $W/data/tetris_rand --bank palette --read_oracle 1 \
      --lr 5e-6 --warmup 0.05 --max_train 7935 --micro_bs ${size% *} --accum ${size#* } --offload on --eval_every 62 "$@" > $W/runs/$n/train.out 2>&1
    grep -qi "out of memory" $W/runs/$n/train.out || break
  done
  CK=$(ls -d $W/runs/$n/checkpoint-* 2>/dev/null | tail -1)
  [ -n "$CK" ] || { echo "PROBLEM: $n did not save a checkpoint" >> $OUT; tail -n 15 $W/runs/$n/train.out >> $OUT; return 1; }
}
SETS=own,snap,oracle,average,other_question,own_other,other_rotation
ONLY=average,other_rotation TEST_JSON=$W/data/tetris_swap/eval.json bash "$HERE/run.sh" usable_eval.py $INIT >> $OUT 2>&1
train nce_swap --feed critic --lam 0 --beta 1 --tau 0.07 --gamma_own 100 --latent_grad_scale 0.1 --read_own 1 --read_swap 1 --epochs 1.5 && check $CK $SETS
train nce_avg --feed average --beta 0 --gamma 0 --epochs 3 && check $CK average,own,oracle
echo finished >> $OUT
