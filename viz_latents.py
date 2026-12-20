"""Pictures of the latents: similarity heatmaps, a shared 2-D map, and 'what the model imagined' blends."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loop_train as lt

K, D, OUT = 8, "/workspace/data/tetris", "/workspace/results/viz"
os.makedirs(OUT, exist_ok=True)
MODELS = [("Released", "/workspace/ckpt/lantern_tetris/checkpoint-0"),
          ("Ours", "/workspace/runs/nce_anchor/checkpoint-156")]
tr = json.load(open(os.path.join(D, "train.json")))
ev = json.load(open(os.path.join(D, "eval.json")))
cache = os.path.join(OUT, "viz_data.pt")

if not os.path.exists(cache):
    data, bank = {}, None
    for name, ckpt in MODELS:
        model, processor = lt.load_model(ckpt, compute_dtype=torch.bfloat16, use_cache=True, attn_implementation="sdpa")
        lt.set_latent_tokens(processor, model, K)
        model.cuda().eval()
        dev = model.device
        coll = lt.Collator(processor, K)
        if bank is None:
            train_ds = lt.SFTTetrisDataset(os.path.join(D, "train.json"), processor)
            assert len(train_ds) == len(tr), (len(train_ds), len(tr))
            chunks = []
            with torch.no_grad():
                for b in DataLoader(train_ds, batch_size=16, collate_fn=coll, num_workers=8):
                    o = lt.apply_latent_compression(model, latent_values=b["latent_values"].to(dev),
                                                    latent_grid_thw=b["latent_grid_thw"].to(dev), latent_size=K)
                    chunks.append(o.float().flatten(1).cpu())
            bank = torch.cat(chunks)
            print("bank", tuple(bank.shape), flush=True)
        eval_ds = lt.SFTTetrisDataset(os.path.join(D, "eval.json"), processor)
        assert len(eval_ds) == len(ev), (len(eval_ds), len(ev))
        P, O = [], []
        with torch.no_grad():
            for b in DataLoader(eval_ds, batch_size=16, collate_fn=coll, num_workers=4):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, preds, oracle = lt.run(model, b, "own", K)
                P.append(preds.float().flatten(1).cpu()); O.append(oracle.float().flatten(1).cpu())
        data[name], data["Oracle"] = torch.cat(P), torch.cat(O)
        print("latents done:", name, flush=True)
        del model
        torch.cuda.empty_cache()
    data["bank"] = bank
    torch.save(data, cache)
data = torch.load(cache)
bank, N = data["bank"], data["Oracle"].shape[0]
mean = bank.mean(0, keepdim=True)
names = sorted({r["shape_C_name"] for r in ev})
shp = np.array([names.index(r["shape_C_name"]) for r in ev])
tdesc = np.array([r["transform_description"] for r in ev])
order = np.lexsort((tdesc, shp))
SETS = ["Released", "Ours", "Oracle"]
TITLES = {"Released": "Released model: written latents", "Ours": "Ours: written latents", "Oracle": "Oracle latents"}

# 1. similarity heatmaps (raw cosine, questions sorted by shape)
sims = {}
for s in SETS:
    Xn = F.normalize(data[s], dim=-1)
    sims[s] = (Xn @ Xn.T).numpy()[order][:, order]
vmin = min(float(v.min()) for v in sims.values())
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, s in zip(axes, SETS):
    im = ax.imshow(sims[s], vmin=vmin, vmax=1.0, cmap="viridis")
    off = (sims[s].sum() - np.trace(sims[s])) / (N * N - N)
    ax.set_title(f"{TITLES[s]}\nmean similarity between questions = {off:.2f}", fontsize=15)
    ax.set_xlabel("test questions, sorted by shape", fontsize=13); ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im, ax=axes, fraction=0.02, label="cosine similarity")
fig.savefig(os.path.join(OUT, "similarity_heatmap.pdf"), dpi=200, bbox_inches="tight")
fig.savefig(os.path.join(OUT, "similarity_heatmap.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

# 2. shared 2-D map: principal axes of the oracle latents, everything projected onto them
X0 = data["Oracle"] - mean
c = X0.mean(0, keepdim=True)
_, _, V = torch.pca_lowrank(X0, q=2, center=True)
proj = {s: (((data[s] - mean) - c) @ V).numpy() for s in SETS}
allp = np.concatenate(list(proj.values()))
lo, hi = allp.min(0), allp.max(0); pad = 0.05 * (hi - lo)
colors = plt.cm.tab20(shp % 20)
fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=True, sharey=True)
for ax, s in zip(axes, SETS):
    ax.scatter(proj[s][:, 0], proj[s][:, 1], c=colors, s=14, alpha=0.85)
    ax.set_title(TITLES[s], fontsize=17)
    ax.tick_params(labelsize=12)
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set_xlabel("oracle principal axis 1", fontsize=14)
axes[0].set_ylabel("oracle principal axis 2", fontsize=14)
fig.savefig(os.path.join(OUT, "latent_map.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "latent_map.png"), dpi=150, bbox_inches="tight"); plt.close(fig)


# 3. 'what the model imagined': similarity-weighted blend of the nearest training strips
def strip(rec):
    return Image.open(os.path.join(D, rec["reasoning_traces"]["intermediate_img_path"])).convert("RGB")


def blend(idx, w):
    ims = [strip(tr[int(i)]) for i in idx]
    W, H = max(im.width for im in ims), max(im.height for im in ims)
    acc = np.zeros((H, W, 3), dtype=np.float64)
    for im, wi in zip(ims, w):
        canvas = Image.new("RGB", (W, H), "white"); canvas.paste(im, (0, 0))
        acc += float(wi) * np.asarray(canvas, dtype=np.float64)
    return acc.clip(0, 255).astype(np.uint8)


bank_n = F.normalize(bank - mean, dim=-1)
pick = np.linspace(0, N - 1, 8).astype(int)
top = {}
for s in ("Released", "Ours"):
    q = F.normalize(data[s][pick] - mean, dim=-1)
    v, i = (q @ bank_n.T).topk(64, dim=-1)
    top[s] = (i.numpy(), torch.softmax(v / 0.07, dim=-1).numpy())
fig, axes = plt.subplots(len(pick), 5, figsize=(22, 2.6 * len(pick)))
heads = ["Question", "Correct rotation (oracle)", "Released: blend of 64 nearest", "Ours: blend of 64 nearest", "Ours: after the snap"]
for r, qi in enumerate(pick):
    rec = ev[int(qi)]
    best = int(top["Ours"][0][r][0])
    hit = float(F.cosine_similarity(bank[best], data["Oracle"][int(qi)], dim=0)) > 0.9999
    panels = [Image.open(os.path.join(D, rec["img_path"])).convert("RGB"), strip(rec),
              blend(*[t[r] for t in top["Released"]]), blend(*[t[r] for t in top["Ours"]]), strip(tr[best])]
    for col, (ax, im) in enumerate(zip(axes[r], panels)):
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title(heads[col], fontsize=12)
    axes[r][4].set_xlabel("matches the correct rotation" if hit else "does not match", fontsize=11,
                          color="green" if hit else "red")
    axes[r][0].set_ylabel(rec["transform_description"].replace(" rotation", ""), fontsize=10)
fig.savefig(os.path.join(OUT, "imagination.pdf"), dpi=130, bbox_inches="tight")
fig.savefig(os.path.join(OUT, "imagination.png"), dpi=130, bbox_inches="tight"); plt.close(fig)
print("saved:", sorted(f for f in os.listdir(OUT) if f.endswith(".png")), flush=True)
