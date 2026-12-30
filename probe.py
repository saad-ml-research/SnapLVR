"""Linear probe: does the model see which way the query shape faces, and does that reach its latents?

A ridge classifier reads (shape, starting orientation) from different places in the model. It is trained on the
random-colour training questions and tested on the colour-swapped test questions, so colour cannot help.
  picture   image tokens of the query panel as they leave the frozen vision encoder
  layer_k   the same tokens after k language-model layers
  slot_k    hidden state at <|lvr_start|> (just before the first latent) after k layers
  latents   the 8 written latents
Columns: shape = right shape out of 17 (chance 0.059); start = right orientation out of 4, given the shape (chance 0.25).

  bash run.sh probe.py <checkpoint> [more checkpoints]
"""
import json, os, sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loop_train as lt
import tetris_keys as tk

K, N_TRAIN = 8, int(os.environ.get("N_TRAIN", 6000))
TRAIN = os.environ.get("TRAIN_JSON", "/workspace/data/tetris_rand/train.json")
TEST = os.environ.get("TEST_JSON", "/workspace/data/tetris_swap/eval.json")
PANEL = (180, 208, 435, 463)  # query panel in the question picture, pixels of a 616 x 666 picture


def panel_tokens(grid):
    """Indices (in reading order) of the merged image tokens that cover the query panel."""
    h, w = int(grid[1]) // 2, int(grid[2]) // 2
    x0, y0, x1, y1 = PANEL
    rows = range(int(y0 / 666 * h), min(h, int(y1 / 666 * h) + 1))
    cols = range(int(x0 / 616 * w), min(w, int(x1 / 616 * w) + 1))
    return torch.tensor([r * w + c for r in rows for c in cols])


@torch.no_grad()
def features(model, loader, layers):
    dev, out = model.device, {}
    put = lambda k, v: out.setdefault(k, []).append(v.flatten(1).to(torch.bfloat16).cpu())
    for b in loader:
        ids, am, P = b["ids"].to(dev), b["am"].to(dev), b["P"]
        grid = b["image_grid_thw"].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            _, latents, _ = lt.run(model, b, "own", K, latents_only=True)
            img = torch.stack(list(model.get_image_features(b["pixel_values"].to(dev), grid)))
            emb = model.get_input_embeddings()(ids)
            is_img = ids == model.config.image_token_id
            emb = emb.masked_scatter(is_img.unsqueeze(-1).expand_as(emb), img.flatten(0, 1).to(emb.dtype))
            pos, _ = model.model.get_rope_index(ids, grid, None, second_per_grid_ts=None, attention_mask=am)
            hs = model.language_model(inputs_embeds=emb[:, :P], attention_mask=am[:, :P], position_ids=pos[:, :, :P],
                                      use_cache=False, output_hidden_states=True, return_dict=True).hidden_states
        sel = panel_tokens(grid[0].tolist())
        where = torch.stack([row.nonzero().squeeze(1)[sel.to(dev)] for row in is_img])
        put("picture", img[:, sel.to(dev)].float())
        for k in layers:
            put(f"layer_{k}", torch.gather(hs[k], 1, where.unsqueeze(-1).expand(-1, -1, hs[k].shape[-1])).float())
            put(f"slot_{k}", hs[k][:, -1].float())
        put("latents", latents)
    return {k: torch.cat(v) for k, v in out.items()}


def ridge(Xtr, y, Xte, n_class, dev, val=0.15):
    """Ridge classifier in dual form (many features, few questions). Strength chosen on held-out training questions."""
    def kernel(A, B, mu, sd):
        G = torch.zeros(len(A), len(B), device=dev)
        for s in range(0, A.shape[1], 8192):
            f = lambda X: (X[:, s:s + 8192].to(dev).float() - mu[s:s + 8192]) / sd[s:s + 8192]
            G += f(A) @ f(B).T
        return G / A.shape[1]
    mu = torch.cat([Xtr[:, s:s + 8192].float().mean(0) for s in range(0, Xtr.shape[1], 8192)]).to(dev)
    sd = torch.cat([Xtr[:, s:s + 8192].float().std(0) for s in range(0, Xtr.shape[1], 8192)]).to(dev).clamp(min=1e-3)
    Y = F.one_hot(y.to(dev), n_class).float() - 1 / n_class
    G = kernel(Xtr, Xtr, mu, sd)
    n = int(len(y) * (1 - val))
    solve = lambda G_, Y_, lam: torch.linalg.solve(G_.double() + lam * torch.eye(len(G_), device=dev, dtype=torch.double), Y_.double()).float()
    best = max((1e-3, 1e-2, 1e-1, 1.0, 10.0), key=lambda lam: float(((G[n:, :n] @ solve(G[:n, :n], Y[:n], lam)).argmax(-1).cpu() == y[n:]).float().mean()))
    return (kernel(Xte, Xtr, mu, sd) @ solve(G, Y, best)).cpu(), best


def main(ckpt):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, processor = lt.load_model(ckpt, compute_dtype=torch.bfloat16, use_cache=True, attn_implementation="sdpa")
    lt.set_latent_tokens(processor, model, K)
    model.to(dev).eval()
    coll = lt.Collator(processor, K)
    names = sorted(s["name"] for s in tk.SHAPES)
    X, Y = [], []
    n_layer = len(model.language_model.layers)
    layers = sorted({max(1, round(n_layer * f)) for f in (0.25, 0.5, 0.75, 1.0)})
    for path, n in ((TRAIN, N_TRAIN), (TEST, None)):
        _, lab = tk.load(path)
        lab = lab[:n]
        ds = Subset(lt.SFTTetrisDataset(path, processor), range(len(lab)))
        X.append(features(model, DataLoader(ds, batch_size=16, collate_fn=coll, num_workers=4), layers))
        Y.append(torch.tensor([names.index(x["shape"]) * 4 + x["start"] for x in lab]))
    print(json.dumps({"ckpt": ckpt, "train": len(Y[0]), "test": len(Y[1])}), flush=True)
    for k in X[0]:
        s, lam = ridge(X[0][k], Y[0], X[1][k], 4 * len(names), dev)
        s = s.view(len(s), len(names), 4)
        shape, start = Y[1] // 4, Y[1] % 4
        given = s[torch.arange(len(s)), shape]
        print(json.dumps({"read from": k, "shape": round(float((s.flatten(1).argmax(-1) // 4 == shape).float().mean()), 3),
                          "start": round(float((given.argmax(-1) == start).float().mean()), 3), "ridge": lam}), flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        main(c)
        torch.cuda.empty_cache()
