"""What are the oracle latents like, and where does our training loss push the written ones?

CPU only, so it can run next to a training job. No language model involved: only the frozen vision encoder.

1. neighbours   How similar are the oracle latents of two strips that share the shape, the starting orientation, ...?
                "twins" show the same two pictures but rotate in opposite directions (90 right / 90 left).
2. colour       Draw a strip in another shape's colour. Is its nearest dictionary entry the one with the same
                shape, or the one with the same colour?
3. averaging    Each oracle latent averages a slice of the strip. Does another way of slicing separate rotations better?
4. loss_target  Put perfect latents (= the oracle) into the Stage 1 loss and let the loss alone move them.
                If they leave the oracle, the loss itself is asking for something other than the oracle.

  bash run.sh oracle_geometry.py [checkpoint]
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loop_train as lt
import tetris_keys as tk

K = 8
DATA = os.environ.get("DATA_DIR", "/workspace/data/tetris")
CKPT = "/workspace/ckpt/lantern_tetris/checkpoint-0"


def cpu_threads():
    """Half of the CPUs this container may use, at most 12, so a training job next to it is not slowed down."""
    n = len(os.sched_getaffinity(0))
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            n = min(n, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, min(12, n // 2))


def recolor(img, old, new):
    """Strips use three flat tones of the shape's colour; swap those pixels exactly."""
    px = np.asarray(img).copy()
    out = px.copy()
    tones = lambda c: [tuple(c), tuple(min(255, v + 60) for v in c), tuple(max(0, v - 60) for v in c)]
    for a, b in zip(tones(old), tones(new)):
        out[(px == np.array(a)).all(-1)] = b
    changed = float((out != px).any(-1).mean())
    assert changed > 0.02, f"recolouring changed only {changed:.1%} of the strip; its colours are not the expected ones"
    return Image.fromarray(out)


@torch.no_grad()
def patches(model, processor, img):
    """Merged patch features of one strip as [rows, columns, D]; same preprocessing as in training."""
    msg = [{"role": "assistant", "content": [{"type": "image", "image": img}]}]
    images, _ = lt.process_vision_info(msg)
    enc = processor(text=processor.apply_chat_template(msg, tokenize=False), images=images, padding=True, return_tensors="pt")
    grid = enc["image_grid_thw"]
    f = model.get_image_features(enc["pixel_values"], grid)[0].float()
    return f.view(int(grid[0, 1]) // 2, int(grid[0, 2]) // 2, -1)


def slices(f, how):
    """[rows, columns, D] -> [K, D]"""
    r, c, d = f.shape
    if how == "rows (as in LanteRn)":
        x = f.reshape(r * c, d)
        x = x[: r * c - (r * c) % K]
        return x.view(K, -1, d).mean(1)
    if how == "columns":
        return torch.stack([p.mean((0, 1)) for p in torch.tensor_split(f, K, dim=1)])
    if how == "blocks 2x4":
        return torch.stack([q.mean((0, 1)) for p in torch.tensor_split(f, 2, dim=0) for q in torch.tensor_split(p, 4, dim=1)])
    raise ValueError(how)


def relation(a, b):
    """How two strips relate. Strip = (shape, start, step); it shows start, ..., start + step."""
    if a == b:
        return "same"
    if a[0] != b[0]:
        return "other shape"
    ends = lambda s: {s[1], (s[1] + s[2]) % 4}
    if {a[2], b[2]} == {1, 3} and ends(a) == ends(b):
        return "twin"
    if a[1] == b[1]:
        return "same shape, same start"
    if (a[1] + a[2]) % 4 == (b[1] + b[2]) % 4:
        return "same shape, same end"
    return "same shape, other"


NAMES = ["twin", "same shape, same start", "same shape, same end", "same shape, other", "other shape"]


def loss_target(Z, count, rel, tau, dedup, beta=1.0, gamma=1.0, mask_twins=False, steps=3000):
    """Minimise the Stage 1 loss over the latents themselves, starting from the oracle. Z: distinct oracles [n, K*D]."""
    w = count / count.sum()
    mu = (w[:, None] * Z).sum(0, keepdim=True)
    R = Z - mu
    # everything happens inside the span of the centred oracles, so work with coordinates there
    U, S, Vh = torch.linalg.svd(R.double(), full_matrices=False)
    keep = S > S[0] * 1e-6
    A = U[:, keep] * S[keep]                                   # coordinates of the oracles
    t = F.normalize(A, dim=-1)
    sim = t @ t.T
    logw = torch.zeros(len(Z), dtype=torch.double) if dedup else count.double().log()
    drop = (sim > 0.999) | torch.eye(len(Z), dtype=torch.bool)  # the target itself is not a negative
    if mask_twins:
        drop |= torch.tensor([[x == "twin" for x in row] for row in rel])

    def nce(a):
        q = F.normalize(a, dim=-1)
        neg = (q @ t.T / tau + logw).masked_fill(drop, float("-inf"))
        pos = (q * t).sum(-1, keepdim=True) / tau
        return torch.logsumexp(torch.cat([pos, neg], 1), 1) - pos.squeeze(1), neg, pos

    a = A.clone().requires_grad_(True)
    opt = torch.optim.Adam([a], lr=float(A.norm(dim=-1).mean()) * 2e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n_el = Z.shape[1]
    for _ in range(steps):
        opt.zero_grad()
        loss = (beta * nce(a)[0] + gamma * (a - A).pow(2).sum(-1) / n_el).sum()
        loss.backward()
        opt.step(); sch.step()
    with torch.no_grad():
        l0, neg, pos = nce(A)
        p = torch.softmax(torch.cat([pos, neg], 1), 1)[:, 1:]  # who the loss pushes away from, at the oracle
        push = {n: float((p * torch.tensor([[x == n for x in row] for row in rel])).sum(-1).mean() / p.sum(-1).mean()) for n in NAMES}
        near = (F.normalize(a, dim=-1) @ t.T).argmax(-1)
        return {"loss_at_oracle": round(float(l0.mean()), 2), "loss_at_best": round(float(nce(a)[0].mean()), 2),
                "cosine_best_vs_oracle": round(float(F.cosine_similarity(a, A, dim=-1).mean()), 3),
                "size_best_vs_oracle": round(float((a.norm(dim=-1) / A.norm(dim=-1)).mean()), 2),
                "nearest_is_own": round(float((near == torch.arange(len(Z))).float().mean()), 3),
                "push_from": {k: round(v, 3) for k, v in push.items()}}


def report(name, rec):
    print(json.dumps({"check": name, **rec}), flush=True)


def main(ckpt):
    torch.set_num_threads(cpu_threads())
    recs, labels = tk.load(os.path.join(DATA, "train.json"), workers=8)
    ids = [tk.strip_id(x) for x in labels]
    strips = sorted(set(ids))
    first = {s: ids.index(s) for s in strips}
    count = torch.tensor([ids[:4000].count(s) for s in strips], dtype=torch.float32)
    report("dictionary", {"entries": len(ids), "different_strips": len(strips), "copies_in_first_4000": [int(count.min()), int(count.max())]})

    model, processor = lt.load_model(ckpt, compute_dtype=torch.float32, use_cache=True, attn_implementation="sdpa")
    lt.set_latent_tokens(processor, model, K)
    model.eval()
    pics = [tk.strip_picture(recs[first[s]], DATA) for s in strips]
    t0, feats = time.time(), []
    for i, im in enumerate(pics):
        feats.append(patches(model, processor, im))
        if i in (4, 49, 99, 149):
            print(f"{i + 1} of {len(pics)} strips, {(time.time() - t0) / (i + 1):.1f} s each", flush=True)

    # check: identical to the training code path
    coll = lt.Collator(processor, K)
    ds = lt.SFTTetrisDataset(os.path.join(DATA, "train.json"), processor)
    b = coll([ds[first[strips[0]]], ds[first[strips[2]]]])
    with torch.no_grad():
        ref = lt.apply_latent_compression(model, latent_values=b["latent_values"], latent_grid_thw=b["latent_grid_thw"], latent_size=K)
    mine = torch.stack([slices(feats[i], "rows (as in LanteRn)") for i in (0, 2)])
    same = float(F.cosine_similarity(ref.float().flatten(1), mine.flatten(1), dim=-1).min())
    report("same_as_training_code", {"cosine": round(same, 5)})
    assert same > 0.999, "preprocessing differs from the training code"

    rel = [[relation(a, b) for b in strips] for a in strips]
    w = (count / count.sum())[:, None]
    for how in ("rows (as in LanteRn)", "columns", "blocks 2x4"):
        Z = torch.stack([slices(f, how) for f in feats]).flatten(1)
        mu = (w * Z).sum(0, keepdim=True)
        n = F.normalize(Z - mu, dim=-1)
        S = n @ n.T
        raw = F.normalize(Z, dim=-1) @ F.normalize(Z, dim=-1).T
        out = {}
        for r in NAMES:
            m = torch.tensor([[x == r for x in row] for row in rel])
            out[r] = round(float(S[m].mean()), 3)
        off = ~torch.eye(len(Z), dtype=torch.bool)
        report("neighbours", {"averaging": how, "similarity_after_removing_mean": out, "raw_similarity": round(float(raw[off].mean()), 3),
                              "size_specific_vs_shared": round(float((Z - mu).norm(dim=-1).mean() / mu.norm()), 3)})
        if how.startswith("rows"):
            Zrow, mu_row, n_row = Z, mu, n

    # colour against shape: each strip redrawn in the colour of the next shape in the list
    names = sorted({s[0] for s in strips})
    pick = [i for i, s in enumerate(strips) if s[1] == s[2] % 4 or s[1] == 0]
    vote = {"same shape": 0, "shape that owns the colour": 0, "other": 0}
    s_shape, s_color = [], []
    for i in pick:
        s = strips[i]
        owner = names[(names.index(s[0]) + 5) % len(names)]
        z = slices(patches(model, processor, recolor(pics[i], tk.COLOR[s[0]], tk.COLOR[owner])), "rows (as in LanteRn)").flatten()[None]
        sim = (F.normalize(z - mu_row, dim=-1) @ n_row.T)[0]
        got = strips[int(sim.argmax())][0]
        vote["same shape" if got == s[0] else "shape that owns the colour" if got == owner else "other"] += 1
        s_shape.append(float(sim[i])); s_color.append(float(sim[strips.index((owner, s[1], s[2]))]))
    report("colour", {"redrawn_strips": len(pick), "nearest_entry_has": {k: round(v / len(pick), 3) for k, v in vote.items()},
                      "similarity_to_same_shape_other_colour": round(float(np.mean(s_shape)), 3),
                      "similarity_to_other_shape_same_colour": round(float(np.mean(s_color)), 3)})

    for name, kw in (("as trained (tau 0.07)", dict(tau=0.07, dedup=False)),
                     ("each strip once", dict(tau=0.07, dedup=True)),
                     ("each strip once, twins not negatives", dict(tau=0.07, dedup=True, mask_twins=True)),
                     ("each strip once, tau 0.2", dict(tau=0.2, dedup=True)),
                     ("each strip once, anchor 100 times stronger", dict(tau=0.07, dedup=True, gamma=100.0))):
        report("loss_target", {"loss": name, **loss_target(Zrow, count, rel, **kw)})
    os.makedirs("/workspace/results", exist_ok=True)
    torch.save({"strips": strips, "count": count, "oracle": Zrow}, "/workspace/results/oracle_geometry.pt")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else CKPT)
