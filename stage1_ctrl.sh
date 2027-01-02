#!/usr/bin/env bash
# nce_avg (after Stage 1) reaches 97%, direct (no Stage 1) 36%. Was it the latent losses, or just 1,055 more updates?
#   plain       as many updates as Stage 1 on the same random-colour questions, but only the authors' loss:
#               no contrastive loss and no distance loss on the written latents
#   plain_avg   then exactly the training of nce_avg
# plain_avg near 36%: the latent losses made the difference.     near 97%: longer training was enough.
#   bash stage1_ctrl.sh     progress: bash progress.sh plain   (then plain_avg)     tests: /workspace/results/plain_eval.txt
HERE="$(cd "$(dirname "$0")" && pwd)"
W=/workspace; INIT=$W/ckpt/lantern_tetris/checkpoint-0; OUT=$W/results/plain_eval.txt; NEW=$W/data/tetris_ood/held_out/held_out.json
export PYTHONPATH=$W/LanteRn PALETTE=1
if [ "$1" != "--inner" ]; then
  ls $INIT/*.safetensors > /dev/null 2>&1 || { echo "PROBLEM: no checkpoint at $INIT"; exit 1; }
  pgrep -f "stage1_ctrl.sh --inner" > /dev/null && { echo "already started"; exit 1; }
  pgrep -f "^python[^ ]* [^ ]*loop_train.py" > /dev/null && { echo "PROBLEM: a training run is already active"; exit 1; }
  free=$(df -BG --output=avail $W | tail -1 | tr -dc 0-9)
  [ "$free" -lt 20 ] && { echo "PROBLEM: only ${free} GB free on $W, 20 needed"; exit 1; }
  nohup bash "$0" --inner > $W/runs/stage1_ctrl.out 2>&1 &
  echo "started: plain, then plain_avg"
  exit 0
fi
cd $W/LanteRn || exit 1
: > $OUT
train() {  # name, start, then the options of this run
  local n=$1 from=$2; shift 2
  mkdir -p $W/runs/$n
  for size in "8 4" "4 8"; do  # smaller batches only if the first try runs out of GPU memory
    python "$HERE/loop_train.py" --out_dir $W/runs/$n --init $from --data_dir $W/data/tetris_rand --beta 0 --lr 5e-6 --warmup 0.05 \
      --max_train 7935 --micro_bs ${size% *} --accum ${size#* } --offload on --eval_every 62 "$@" > $W/runs/$n/train.out 2>&1
    grep -qi "out of memory" $W/runs/$n/train.out || break
  done
  CK=$(ls -d $W/runs/$n/checkpoint-* 2>/dev/null | tail -1)
  [ -n "$CK" ] || { echo "PROBLEM: $n did not save a checkpoint" >> $OUT; tail -n 15 $W/runs/$n/train.out >> $OUT; exit 1; }
}
train plain $INIT --feed oracle --bank data --gamma 0.05 --epochs 4.26
train plain_avg $CK --feed average --bank palette --gamma 0 --read_oracle 1 --epochs 3
for t in $W/data/tetris_swap/eval.json $W/data/tetris/eval.json $NEW; do
  ONLY=average,own,oracle TEST_JSON=$t bash "$HERE/run.sh" usable_eval.py $CK >> $OUT 2>&1
done
echo finished >> $OUT
