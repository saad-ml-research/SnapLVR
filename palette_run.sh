#!/usr/bin/env bash
# Stage 1 where colour says nothing about the shape, then the landing stage. Two runs, one after the other:
#   nce_color   from the released model: contrastive loss against every strip in every colour (same settings as nce_anchor)
#   nce_land    from nce_color: distance term 100 times stronger
# Each checkpoint is tested as soon as it is ready; results are collected in /workspace/results/palette_eval.txt
#   bash palette_run.sh            progress:  bash progress.sh nce_color   /   bash progress.sh nce_land
HERE="$(cd "$(dirname "$0")" && pwd)"
W=/workspace; D=$W/data/tetris_rand
export PYTHONPATH=$W/LanteRn
if [ "$1" != "--inner" ]; then
  pgrep -f "^python[^ ]* [^ ]*loop_train.py" > /dev/null && { echo "a training run is already active"; exit 1; }
  if [ ! -f "$D/train.json" ]; then
    echo "making the random-colour questions (a few minutes)"
    (cd $W/LanteRn && python "$HERE/gen_compat.py" --output_dir "$D.part" --color_intermediate --default_option_colors --random_colors) > /tmp/rand.log 2>&1 \
      && mv "$D.part" "$D" || { tail -n 15 /tmp/rand.log; exit 1; }
  fi
  (cd $W/LanteRn && python "$HERE/tetris_keys.py" "$D/eval.json" "$D/train.json") || exit 1
  nohup bash "$0" --inner > $W/runs/palette_run.out 2>&1 &
  echo "started: nce_color, then nce_land"
  exit 0
fi
cd $W/LanteRn || exit 1
COMMON="--data_dir $D --feed critic --lam 0 --beta 1 --tau 0.07 --bank palette --lr 5e-6 --warmup 0.1 --epochs 1.25 --max_train 4000 --latent_grad_scale 0.1"
mkdir -p $W/runs/nce_color $W/runs/nce_land $W/results
# test one checkpoint on colour-swapped questions, with every strip in every colour in the dictionary
check() {
  PALETTE=1 TEST_JSON=$W/data/tetris_swap/eval.json bash "$HERE/run.sh" usable_eval.py "$1" >> $W/results/palette_eval.txt 2>&1
}
ONLY=own,snap,oracle check $W/runs/nce_anchor/checkpoint-156
python "$HERE/loop_train.py" --out_dir $W/runs/nce_color --init $W/ckpt/lantern_tetris/checkpoint-0 --gamma_own 1 $COMMON > $W/runs/nce_color/train.out 2>&1
C=$W/runs/nce_color/checkpoint-156
ls $C/*.safetensors > /dev/null 2>&1 || { echo "nce_color did not finish"; exit 1; }
check $C
python "$HERE/loop_train.py" --out_dir $W/runs/nce_land --init $C --gamma_own 100 $COMMON > $W/runs/nce_land/train.out 2>&1
L=$W/runs/nce_land/checkpoint-156
ls $L/*.safetensors > /dev/null 2>&1 && check $L
echo finished
