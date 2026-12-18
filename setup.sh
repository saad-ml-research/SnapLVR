#!/usr/bin/env bash
# Reinstall Python packages after a machine restart (packages do not persist; /workspace does).
pip install -q "transformers==4.57.1" accelerate qwen-vl-utils termcolor fuzzywuzzy python-Levenshtein wandb pyarrow matplotlib
python - <<'EOF'
import transformers, torch
print("ok: transformers", transformers.__version__, "| torch", torch.__version__, "| cuda", torch.cuda.is_available())
EOF
