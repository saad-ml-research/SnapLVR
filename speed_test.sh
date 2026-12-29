#!/usr/bin/env bash
# How fast is Stage 1 with several questions per batch, and does it fit?  Waits for running training to finish first.
#   nohup bash speed_test.sh > /dev/null 2>&1 &      result: /workspace/results/speed_test.txt
HERE="$(cd "$(dirname "$0")" && pwd)"; W=/workspace; R=$W/results/speed_test.txt
export PYTHONPATH=$W/LanteRn
while pgrep -f "palette_run.sh --inner" > /dev/null || pgrep -f "^python[^ ]* [^ ]*loop_train.py" > /dev/null; do sleep 30; done
cd $W/LanteRn || exit 1; : > "$R"
for m in 1 2 4 8; do
  off=on; [ $m = 1 ] && off=off
  L=/tmp/speed_$m.log
  python "$HERE/loop_train.py" --out_dir /tmp/speed_$m --init $W/runs/nce_color/checkpoint-156 --data_dir $W/data/tetris_rand \
    --feed critic --lam 0 --gamma_own 1 --beta 1 --lr 5e-6 --latent_grad_scale 0.1 --max_train 160 --epochs 1 \
    --micro_bs $m --accum $((32 / m)) --offload $off --log_every 1 --eval_every 1000 --n_eval 16 --no_save > $L 2>&1
  python - $m $off $L >> "$R" <<'PY'
import json, sys
m, off, path = sys.argv[1:]
rows = [json.loads(l) for l in open(path) if l.startswith('{"step"') and "min_elapsed" in l]
if len(rows) < 2:
    text = open(path).read()
    print(json.dumps({"questions_per_batch": int(m), "result": "out of memory" if "OutOfMemory" in text or "out of memory" in text else "failed: " + text.strip()[-200:]}))
else:
    sec = (rows[-1]["min_elapsed"] - rows[0]["min_elapsed"]) * 60 / ((rows[-1]["step"] - rows[0]["step"]) * 32)
    print(json.dumps({"questions_per_batch": int(m), "optimizer_in_cpu_memory": off, "seconds_per_question": round(sec, 2),
                      "gpu_gb": rows[-1]["gpu_gb"], "hours_for_24000_questions": round(sec * 24000 / 3600, 1)}))
PY
done
echo finished >> "$R"
