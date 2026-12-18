#!/usr/bin/env bash
# Show the evaluation lines of a training run:  bash progress.sh <run_name>
RUN="/workspace/runs/$1"
grep acc_own "$RUN/train.out" | python3 -c "
import sys, json
for l in sys.stdin:
    d = json.loads(l)
    print(d['step'], 'own', d['acc_own'], 'oracle', d['acc_oracle'], 'zeros', d.get('acc_zeros'),
          'retr', round(d.get('retrieval_centered_at1', 0), 3), 'sim_pred', round(d.get('sim_within_pred', 0), 3))"
tail -n 1 "$RUN/train.out" | cut -c1-200
grep -c Traceback "$RUN/train.out" | sed 's/^/tracebacks: /'
pgrep -f "loop_train.py" > /dev/null && echo "status: running" || echo "status: not running"
