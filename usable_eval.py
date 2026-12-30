"""What do the written latents say, and does the model use them?  No training, inference only.

First, what the written latents say: which strip of the training dictionary are they closest to, and which parts of it
are right (shape, starting orientation, rotation step, final orientation)? A "twin" shows the right two pictures but
rotates in the opposite direction.

Then every line below edits the latents, pastes them into the slots and lets the model answer.
  own              written latents, unchanged
  shrink_a         mean + a * (written - mean)
  norm             question-specific part rescaled to the usual oracle size
  pca_32           question-specific part projected on the 32 main oracle directions, then rescaled
  soft_0.05        weighted average of dictionary entries, softmax(similarity / 0.05)
  snap             nearest dictionary entry
  mix_0.5          halfway between the written latents and this question's oracle (diagnosis only)
  oracle           this question's oracle latents
  oracle_x         oracle with its question-specific part enlarged (is size alone enough to break the reader?)
  zeros            nothing in the slots (all zeros)
  average          the average oracle latents, the same for every question
  other_question   oracle latents of another question, about another shape
  own_other        written latents of that other question
  other_rotation   oracle latents of the same shape under a DIFFERENT rotation than the text says
Columns
  acc / dev / test  accuracy on all questions / the first 200 (choose settings here) / the rest
  unrotated         share of answers that pick the option showing the query shape not rotated at all
  follows           share of answers that pick the option shown by the latents in the slots, whether right or wrong

  bash run.sh usable_eval.py <checkpoint> [more checkpoints]
  ONLY=own,snap,oracle bash run.sh usable_eval.py <checkpoint>                                (fewer lines, faster)
  PALETTE=1 bash run.sh usable_eval.py <checkpoint>      (dictionary with every strip in every colour)
  TEST_JSON=/workspace/data/tetris_swap/eval.json bash run.sh usable_eval.py <checkpoint>     (another test set)
"""
import json, os, random, sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loop_train as lt
import tetris_keys as tk

K, N_DEV = 8, 200
PAL = os.environ.get("PALETTE") == "1"  # dictionary = every strip in every colour, so colour alone cannot find the shape
DATA = os.environ.get("DATA_DIR", "/workspace/data/tetris")
TEST = os.environ.get("TEST_JSON", os.path.join(DATA, "eval.json"))


def twin(s):
    """Same two pictures, opposite direction. 180-degree strips have no twin."""
    return {1: (s[0], (s[1] + 1) % 4, 3, *s[3:]), 3: (s[0], (s[1] + 3) % 4, 1, *s[3:])}.get(s[2])


def share(flags):
    flags = list(flags)
    return round(sum(flags) / len(flags), 3) if flags else None


def main(ckpt):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_recs, train_lab = tk.load(os.path.join(DATA, "train.json"))
    recs, lab = tk.load(TEST)
    owner = [(r.get("color_owner", x["shape"]),) if PAL else () for r, x in zip(recs, lab)]
    N = len(lab)
    ids = [tk.strip_id(x) for x in train_lab]
    strips = sorted(set(ids))
    where = {s: i for i, s in enumerate(strips)}
    count = torch.tensor([ids.count(s) for s in strips], dtype=torch.float32, device=dev)

    model, processor = lt.load_model(ckpt, compute_dtype=torch.bfloat16, use_cache=True, attn_implementation="sdpa")
    lt.set_latent_tokens(processor, model, K)
    model.to(dev).eval()
    real = lt.apply_latent_compression
    coll = lt.Collator(processor, K)
    letters = torch.tensor(coll.letters, device=dev)
    train_ds = lt.SFTTetrisDataset(os.path.join(DATA, "train.json"), processor)
    one_each = Subset(train_ds, [ids.index(s) for s in strips])
    D = torch.cat([real(model, latent_values=b["latent_values"].to(dev), latent_grid_thw=b["latent_grid_thw"].to(dev),
                        latent_size=K).float().flatten(1)
                   for b in DataLoader(one_each, batch_size=16, collate_fn=coll, num_workers=4)])
    if PAL:
        import palette
        strips, D = palette.build(model, processor, real, train_recs, train_lab, DATA, K)
        where, count = {s: i for i, s in enumerate(strips)}, torch.ones(len(strips), device=dev)
    mean = (count[:, None] * D).sum(0, keepdim=True) / count.sum()
    B = D - mean
    Bn = F.normalize(B, dim=-1)
    size = (count * B.norm(dim=-1)).sum() / count.sum()
    print("dictionary:", len(ids), "entries,", len(strips), "different strips", flush=True)
    batches = list(DataLoader(lt.SFTTetrisDataset(TEST, processor), batch_size=16, collate_fn=coll, num_workers=4))

    def answers(feed, Z=None):
        out, H, O, i = [], [], [], 0
        for b in batches:
            n = len(b["gold"])
            if Z is not None:
                z = Z[i:i + n].view(n, K, -1)
                lt.apply_latent_compression = lambda *a, **k: z
            i += n
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    hidden, preds, oracle = lt.run(model, b, feed, K)
            finally:
                lt.apply_latent_compression = real
            idx = (b["ans_pos"].clamp(min=1) - 1).to(dev)
            w = model.lm_head.weight.dtype
            out.append(model.lm_head(hidden[torch.arange(n, device=dev), idx].to(w)).float()[:, letters].argmax(-1).cpu())
            H.append(preds.flatten(1)); O.append(oracle.flatten(1))
        return torch.cat(out).tolist(), torch.cat(H), torch.cat(O)

    free, H, O = answers("own")
    gold = [x["letter"][x["end"]] for x in lab]
    assert gold == torch.cat([b["gold"] for b in batches]).tolist(), "labels do not match the data loader"
    R = H - mean
    nearest = lambda X: [strips[j] for j in (F.normalize(X - mean, dim=-1) @ Bn.T).argmax(-1).tolist()]
    got, true = nearest(H), [(*tk.strip_id(x), *o) for x, o in zip(lab, owner)]
    hit = [g[0] == t[0] for g, t in zip(got, true)]
    end = lambda s: (s[1] + s[2]) % 4
    U = torch.linalg.svd(B, full_matrices=False)[2]
    inside = ((R @ U.T).norm(dim=-1) / R.norm(dim=-1)).pow(2).mean()
    says = {"exact strip": share(g == t for g, t in zip(got, true)), "shape": share(hit),
            "if shape is right": {
                "start": share(g[1] == t[1] for g, t, h in zip(got, true, hit) if h),
                "step": share(g[2] == t[2] for g, t, h in zip(got, true, hit) if h),
                "end": share(end(g) == end(t) for g, t, h in zip(got, true, hit) if h),
                "exact": share(g == t for g, t, h in zip(got, true, hit) if h),
                "twin": share(g == twin(t) for g, t, h in zip(got, true, hit) if h),
                "start is off by (degrees clockwise)": {
                    90 * k: share((g[1] - t[1]) % 4 == k for g, t, h in zip(got, true, hit) if h) for k in range(4)}}}
    if PAL:
        same = [g[3] == t[3] for g, t in zip(got, true)]
        says["colour"] = share(same)
        says["shape, if colour is right (chance 0.059)"] = share(h for h, c in zip(hit, same) if c)
    elif all("color_owner" in r for r in recs):
        says["shape that owns the colour"] = share(g[0] == r["color_owner"] for g, r in zip(got, recs))
    print(json.dumps({"ckpt": ckpt, "test": TEST, "n": N, "written_latents_say": says}), flush=True)
    print(json.dumps({"size_specific_written": round(float(R.norm(dim=-1).mean()), 1), "size_specific_oracle": round(float((O - mean).norm(dim=-1).mean()), 1),
                      "size_shared": round(float(mean.norm()), 1), "written_share_inside_oracle_span": round(float(inside), 3),
                      "cosine_specific_written_vs_oracle": round(float(F.cosine_similarity(R, O - mean, dim=-1).mean()), 3)}), flush=True)

    rescale = lambda X: mean + F.normalize(X, dim=-1) * size
    rng = random.Random(0)
    other = [rng.choice([k for k in (1, 2, 3) if k != x["step"]]) for x in lab]
    have = all((x["shape"], x["start"], k, *o) in where for x, k, o in zip(lab, other, owner))
    sets = {"own": H, "shrink_0.4": mean + 0.4 * R, "shrink_0.7": mean + 0.7 * R, "norm": rescale(R),
            "pca_32": rescale((R @ U[:32].T) @ U[:32]),
            "soft_0.05": torch.softmax(F.normalize(R, dim=-1) @ Bn.T / 0.05 + count.log(), dim=-1) @ D,
            "snap": D[[where[g] for g in got]], "mix_0.5": 0.5 * H + 0.5 * O, "oracle": O,
            "oracle_x1.5": mean + 1.5 * (O - mean), "oracle_x2.4": mean + 2.4 * (O - mean)}
    if have:
        sets["other_rotation"] = D[[where[(x["shape"], x["start"], k, *o)] for x, k, o in zip(lab, other, owner)]]
    # do the slots matter at all? the picture and the text stay the same, only the latents change
    pick = [rng.choice([j for j, y in enumerate(lab) if y["shape"] != x["shape"]]) for x in lab]
    sets.update({"zeros": torch.zeros_like(H), "average": mean.expand_as(H).clone(), "other_question": O[pick], "own_other": H[pick]})
    only = [v for v in os.environ.get("ONLY", "").split(",") if v]
    if only:
        sets = {k: v for k, v in sets.items() if k in only}
    keep = {}
    for name, Z in sets.items():
        a = keep[name] = answers("oracle", Z)[0]
        # the option the pasted latents show; for the oracle lines this is known, otherwise it is the nearest entry
        shown = true if name.startswith("oracle") else [(x["shape"], x["start"], k) for x, k in zip(lab, other)] \
            if name == "other_rotation" else [(None, 0, 0)] * N if name in ("zeros", "average") else nearest(Z)
        ok = [int(p == g) for p, g in zip(a, gold)]
        print(json.dumps({"latents": name, "acc": share(ok), "dev": share(ok[:N_DEV]), "test": share(ok[N_DEV:]),
                          "unrotated": share(p == x["letter"][x["start"]] for p, x in zip(a, lab)),
                          "follows": share(p == x["letter"][end(s)] for p, x, s in zip(a, lab, shown) if s[0] == x["shape"])}), flush=True)
    kind = ["exact" if g == t else "twin" if g == twin(t) else "same shape, other rotation" if h else "other shape"
            for g, t, h in zip(got, true, hit)]
    if "snap" not in keep:
        return
    print(json.dumps({"snap accuracy by what it found": {k: [kind.count(k), share(p == g for p, g, q in zip(keep["snap"], gold, kind) if q == k)]
                                                          for k in ("exact", "twin", "same shape, other rotation", "other shape")}}), flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        for c in sys.argv[1:]:
            main(c)
            torch.cuda.empty_cache()
