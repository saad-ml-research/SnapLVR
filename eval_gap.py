"""Reproduce the oracle-vs-own latent gap on LanteRn-Tetris (eval split).

Conditions:
  oracle  - latents computed from the ground-truth rotation strip
  own     - the model's own generated latents (normal inference)
  zeros   - latents replaced with zeros
  random  - latents replaced with Gaussian noise
  swap    - oracle latents taken from a different, random sample

Run from the LanteRn repo root:
  PYTHONPATH=/workspace/LanteRn python /workspace/lvr-loop/eval_gap.py \
      --ckpt /workspace/ckpt/lantern_tetris/checkpoint-0 --data_dir /workspace/data/tetris
"""
import argparse
import json
import os
from collections import Counter
from functools import partial

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from evals import run_batch_inference
from evals.generalization import DistractorDataset, _extract_answer, build_distractor_map
from src.datasets.sft_tetris_data import SFTTetrisDataset, collate_fn_generate
from src.models import load_model
from src.train import set_latent_tokens


@torch.no_grad()
def run(model, processor, ds, bs, use_gt, perturbation, desc):
    loader = DataLoader(ds, batch_size=bs, collate_fn=partial(collate_fn_generate, processor=processor))
    processor.tokenizer.padding_side = "left"
    rows = []
    for inputs, labels in tqdm(loader, desc=desc):
        n = inputs["input_ids"].shape[1]
        out = run_batch_inference(
            model, inputs, use_lvr=True, use_gt=use_gt, perturbation=perturbation, output_attentions=False
        )
        seqs = out.sequences if hasattr(out, "sequences") else out
        gens = processor.tokenizer.batch_decode(seqs[:, n:], skip_special_tokens=False)
        for g, y in zip(gens, labels):
            rows.append({
                "pred": _extract_answer(g),
                "gold": y.strip().lower(),
                "lvr": "<|lvr_start|>" in g,
                "text": g.replace("<|endoftext|>", "").replace("<|im_end|>", "")[:500],
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", default="eval")
    ap.add_argument("--latent_size", type=int, default=8)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--limit", type=int, default=None, help="first N samples only (quick check)")
    ap.add_argument("--out", default="/workspace/results/gap_eval.json")
    args = ap.parse_args()

    model, processor = load_model(
        args.ckpt, compute_dtype=torch.bfloat16, use_cache=True, attn_implementation=args.attn
    )
    set_latent_tokens(processor, model, args.latent_size)
    model.eval().cuda()

    ds = SFTTetrisDataset(os.path.join(args.data_dir, f"{args.split}.json"), processor, use_lvr=True)
    if args.limit:
        ds.dataset = ds.dataset[: args.limit]
    swap_ds = DistractorDataset(ds, build_distractor_map(ds))
    conditions = [
        ("oracle", ds, True, None),
        ("own", ds, False, None),
        ("zeros", ds, True, "zeros"),
        ("random", ds, True, "random"),
        ("swap", swap_ds, True, None),
    ]

    results = {}
    for name, d, use_gt, pert in conditions:
        rows = run(model, processor, d, args.bs, use_gt, pert, name)
        acc = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
        results[name] = {
            "acc": acc,
            "n": len(rows),
            "lvr_rate": sum(r["lvr"] for r in rows) / len(rows),
            "pred_dist": dict(Counter(r["pred"] or "none" for r in rows)),
            "rows": rows,
        }
        print(f"[{name}] acc={acc:.3f} n={len(rows)} example: {rows[0]['text'][:200]!r}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"))
    print("\n== LanteRn-Tetris, split:", args.split, "| checkpoint:", args.ckpt)
    print(f"{'condition':10s} {'acc':>6s} {'n':>5s} {'uses latents':>13s}  predictions")
    for name, r in results.items():
        print(f"{name:10s} {100 * r['acc']:6.1f} {r['n']:5d} {100 * r['lvr_rate']:12.0f}%  {r['pred_dist']}")
    print("chance = 25.0")


if __name__ == "__main__":
    main()
