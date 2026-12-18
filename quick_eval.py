"""Does a checkpoint use its latents?  Accuracy with its own latents, the oracle latents,
another question's oracle latents, and zeros, on any test file.

  bash run.sh quick_eval.py --ckpt /workspace/runs/pf_base/checkpoint-498 --json /workspace/data/paperfold/held_out/held_out.json
"""
import argparse, json, os, sys
import torch
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loop_train as lt

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--json", required=True, nargs="+")
args = ap.parse_args()
K = 8
real_alc = lt.apply_latent_compression

model, processor = lt.load_model(args.ckpt, compute_dtype=torch.bfloat16, use_cache=True, attn_implementation="sdpa")
lt.set_latent_tokens(processor, model, K)
model.cuda().eval()
dev = model.device
coll = lt.Collator(processor, K)
letters = torch.tensor(coll.letters, device=dev)


def answer_ok(hidden, b):
    idx = (b["ans_pos"].clamp(min=1) - 1).to(dev)
    ar = torch.arange(len(idx), device=dev)
    lg = model.lm_head(hidden[ar, idx].to(model.lm_head.weight.dtype)).float()[:, letters]
    return (lg.argmax(-1).cpu() == b["gold"]).float()


def read_with(b, latents):
    lt.apply_latent_compression = lambda *a, **k: latents
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden, _, _ = lt.run(model, b, "oracle", K)
    finally:
        lt.apply_latent_compression = real_alc
    return answer_ok(hidden, b)


for path in args.json:
    ds = lt.SFTTetrisDataset(path, processor)
    acc = {k: [] for k in ("own", "oracle", "other_question_oracle", "zeros")}
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=16, collate_fn=coll, num_workers=4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden, preds, oracle = lt.run(model, b, "own", K)
                acc["own"].append(answer_ok(hidden, b))
                hidden, _, _ = lt.run(model, b, "oracle", K)
                acc["oracle"].append(answer_ok(hidden, b))
            oracle = oracle.float()
            acc["other_question_oracle"].append(read_with(b, torch.roll(oracle, 1, dims=0)))
            acc["zeros"].append(read_with(b, torch.zeros_like(oracle)))
    out = {"ckpt": args.ckpt, "set": path, "n": len(ds)}
    out.update({f"acc_{k}": round(float(torch.cat(v).mean()), 3) for k, v in acc.items()})
    print(json.dumps(out), flush=True)
