#!/usr/bin/env bash
# Longer Stage 1 on random-colour questions: 3 passes over all 7,935 questions, starting from nce_land.
# Every saved checkpoint is tested, which gives the learning curve for colour, shape and starting orientation.
#   bash long_run.sh          progress:  bash progress.sh nce_long      tests: /workspace/results/long_eval.txt
HERE="$(cd "$(dirname "$0")" && pwd)"
W=/workspace; R=$W/runs/nce_long; INIT=$W/runs/nce_land/checkpoint-156
export PYTHONPATH=$W/LanteRn
if [ "$1" != "--inner" ]; then
  pgrep -f "^python[^ ]* [^ ]*loop_train.py" > /dev/null && { echo "a training run is already active"; exit 1; }
  ls $INIT/*.safetensors > /dev/null 2>&1 || { echo "PROBLEM: no checkpoint at $INIT"; exit 1; }
  nohup bash "$0" --inner > $W/runs/long_run.out 2>&1 &
  echo "started: nce_long"
  exit 0
fi
cd $W/LanteRn || exit 1
mkdir -p $R $W/results
check() {
  PALETTE=1 ONLY=own,snap,oracle TEST_JSON=$W/data/tetris_swap/eval.json bash "$HERE/run.sh" usable_eval.py "$1" >> $W/results/long_eval.txt 2>&1
}
check $INIT
python "$HERE/loop_train.py" --out_dir $R --init $INIT --data_dir $W/data/tetris_rand --feed critic --lam 0 --beta 1 --tau 0.07 \
  --bank palette --gamma_own 100 --lr 5e-6 --warmup 0.05 --epochs 3 --max_train 7935 --latent_grad_scale 0.1 \
  --micro_bs 8 --accum 4 --offload on --save_every 186 --eval_every 62 > $R/train.out 2>&1
for c in $(ls -d $R/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do check $c; done
echo finished
