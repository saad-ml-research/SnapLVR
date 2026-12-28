"""Why can the model not answer from its own written latents?  No training, inference only.

Each variant edits the written latents and pastes them back into the slots; the model then answers.
  own           written latents, unchanged
  shrink_a      mean + a * (written - mean)            is the question-specific part too large?
  norm          question-specific part rescaled to the typical oracle size
  pca_r         question-specific part projected on the top r oracle directions, then rescaled
  soft_t        weighted average of dictionary entries, softmax(similarity / t)
  snap          nearest dictionary entry
  mix_w         (1 - w) * written + w * this question's oracle   (diagnosis only, uses the oracle)
  oracle        this question's oracle latents         (upper bound)
Accuracy is given on the first 200 test questions (dev: choose settings here) and the rest (test).

  bash run.sh usable_eval.py /workspace/runs/nce_anchor/checkpoint-156
"""
import json, os, sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loop_train as lt

K, N_DEV = 8, 200
data_dir = os.environ.get("DATA_DIR", "/workspace/data/tetris")


def make_variants(H, O, bank):
    """H, O: written and oracle latents [N, K*D]; bank: dictionary [M, K*D]. Returns {name: latents}, stats."""
    mean = bank.mean(0, keepdim=True)
    R, B = H - mean, bank - mean
    size = B.norm(dim=-1).mean()
    rescale = lambda X: X / X.norm(dim=-1, keepdim=True).clamp(min=1e-6) * size
    sim = F.normalize(R, dim=-1) @ F.normalize(B, dim=-1).T
    out = {"own": H}
    for a in (0.2, 0.4, 0.6, 0.8):
        out[f"shrink_{a}"] = mean + a * R
    out["norm"] = mean + rescale(R)
    q = min(256, min(B.shape) - 1)
    V = torch.pca_lowrank(B, q=q, center=False, niter=4)[2]
    for r in (32, 256):
        P = V[:, :r]
        out[f"pca_{r}"] = mean + rescale((R @ P) @ P.T)
    for t in (0.02, 0.05, 0.1):
        out[f"soft_{t}"] = torch.softmax(sim / t, dim=-1) @ bank
    out["snap"] = bank[sim.argmax(-1)]
    for w in (0.25, 0.5, 0.75):
        out[f"mix_{w}"] = (1 - w) * H + w * O
    out["oracle"] = O
    in_span = ((R @ V).norm(dim=-1) / R.norm(dim=-1)).pow(2).mean()
    stats = {"size_specific_written": R.norm(dim=-1).mean(), "size_specific_oracle": (O - mean).norm(dim=-1).mean(),
             "size_shared": mean.norm(), "written_share_in_oracle_directions": in_span,
             "cos_specific_written_oracle": F.cosine_similarity(R, O - mean, dim=-1).mean()}
    return out, {k: round(float(v), 3) for k, v in stats.items()}


def main(ckpt):
    model, processor = lt.load_model(ckpt, compute_dtype=torch.bfloat16, use_cache=True, attn_implementation="sdpa")
    lt.set_latent_tokens(processor, model, K)
    model.cuda().eval()
    dev, real = model.device, lt.apply_latent_compression
    coll = lt.Collator(processor, K)
    letters = torch.tensor(coll.letters, device=dev)
    ds = {s: lt.SFTTetrisDataset(os.path.join(data_dir, f"{s}.json"), processor) for s in ("train", "eval")}
    bank = torch.cat([real(model, latent_values=b["latent_values"].to(dev), latent_grid_thw=b["latent_grid_thw"].to(dev),
                           latent_size=K).float().flatten(1)
                      for b in DataLoader(ds["train"], batch_size=16, collate_fn=coll, num_workers=8)])
    print("dictionary:", tuple(bank.shape), flush=True)
    batches = list(DataLoader(ds["eval"], batch_size=16, collate_fn=coll, num_workers=4))

    def answer(b, feed):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden, preds, oracle = lt.run(model, b, feed, K)
        idx = (b["ans_pos"].clamp(min=1) - 1).to(dev)
        lg = model.lm_head(hidden[torch.arange(len(idx), device=dev), idx].to(model.lm_head.weight.dtype)).float()[:, letters]
        return (lg.argmax(-1).cpu() == b["gold"]).float(), preds, oracle

    first = [answer(b, "own") for b in batches]
    free = torch.cat([f[0] for f in first])
    H, O = (torch.cat([f[i] for f in first]).flatten(1) for i in (1, 2))
    variants, stats = make_variants(H, O, bank)
    print(json.dumps({"ckpt": ckpt, "n": len(free), "own_free_running": round(float(free.mean()), 3), **stats}), flush=True)
    for name, Z in variants.items():
        ok, i = [], 0
        for b in batches:
            z = Z[i:i + len(b["gold"])].view(len(b["gold"]), K, -1); i += len(z)
            lt.apply_latent_compression = lambda *a, **k: z
            try:
                ok.append(answer(b, "oracle")[0])
            finally:
                lt.apply_latent_compression = real
        ok = torch.cat(ok)
        print(json.dumps({"latents": name, "all": round(float(ok.mean()), 3), "dev": round(float(ok[:N_DEV].mean()), 3),
                          "test": round(float(ok[N_DEV:].mean()), 3)}), flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        for c in sys.argv[1:]:
            main(c)
            torch.cuda.empty_cache()
