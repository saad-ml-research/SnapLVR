"""Own / oracle / snap accuracy and latent retrieval on several test sets, for several checkpoints."""
import json, os, sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loop_train as lt

K = 8
SETS = [("released_test", "/workspace/data/tetris/eval.json"),
        ("regen_control", "/workspace/data/tetris_regen/eval.json"),
        ("held_out_shapes", "/workspace/data/tetris_ood/held_out/held_out.json")]
MODELS = [("released", "/workspace/ckpt/lantern_tetris/checkpoint-0"),
          ("ours", "/workspace/runs/nce_anchor/checkpoint-156")]
if len(sys.argv) > 1:  # optional: names of the test sets to run
    SETS = [x for x in SETS if x[0] in sys.argv[1:]]
real_alc = lt.apply_latent_compression
bank_cpu = torch.load("/workspace/results/viz/viz_data.pt")["bank"]

for mname, ckpt in MODELS:
    model, processor = lt.load_model(ckpt, compute_dtype=torch.bfloat16, use_cache=True, attn_implementation="sdpa")
    lt.set_latent_tokens(processor, model, K)
    model.cuda().eval()
    dev = model.device
    coll = lt.Collator(processor, K)
    letters = torch.tensor(coll.letters, device=dev)
    bank = bank_cpu.to(dev)
    mean = bank.mean(0, keepdim=True)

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

    for sname, path in SETS:
        recs = json.load(open(path))
        ds = lt.SFTTetrisDataset(path, processor)
        assert len(ds) == len(recs)
        names = sorted({r["shape_C_name"] for r in recs})
        shp = torch.tensor([names.index(r["shape_C_name"]) for r in recs])
        P, O, own, orc = [], [], [], []
        with torch.no_grad():
            for b in DataLoader(ds, batch_size=16, collate_fn=coll, num_workers=4):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hidden, preds, oracle = lt.run(model, b, "own", K)
                    own.append(answer_ok(hidden, b))
                    hidden, _, _ = lt.run(model, b, "oracle", K)
                    orc.append(answer_ok(hidden, b))
                P.append(preds.float().flatten(1)); O.append(oracle.float().flatten(1))
            P, O = torch.cat(P), torch.cat(O)
            dicts = {"train": bank, "train_plus_this_set": torch.cat([bank, O]), "this_set_only": O}
            dn = {k: F.normalize(v - mean, dim=-1) for k, v in dicts.items()}
            snap = {k: [] for k in dicts}; hit = {k: [] for k in dicts}
            s = 0
            for b in DataLoader(ds, batch_size=16, collate_fn=coll, num_workers=4):
                e = s + len(b["gold"])
                q = F.normalize(P[s:e] - mean, dim=-1)
                for k in dicts:
                    got = dicts[k][(q @ dn[k].T).argmax(-1)]
                    hit[k].append((F.cosine_similarity(got, O[s:e], dim=-1) > 0.9999).float().cpu())
                    snap[k].append(read_with(b, got.view(e - s, K, -1)))
                s = e
        N = P.shape[0]; a = torch.arange(N)
        On = F.normalize(O, dim=-1)
        same = ((On @ On.T) > 0.9999).cpu()
        top = (F.normalize(P - mean, dim=-1) @ F.normalize(O - mean, dim=-1).T).argmax(-1).cpu()
        out = {"model": mname, "set": sname, "n": N,
               "acc_own": round(float(torch.cat(own).mean()), 3),
               "acc_oracle": round(float(torch.cat(orc).mean()), 3),
               "retrieval_in_set": round(float(same[a, top].float().mean()), 3),
               "chance_retrieval": round(float(same.float().mean()), 3),
               "right_shape": round(float((shp[top] == shp).float().mean()), 3)}
        for k in dicts:
            out[f"acc_snap[{k}]"] = round(float(torch.cat(snap[k]).mean()), 3)
            out[f"snap_hit[{k}]"] = round(float(torch.cat(hit[k]).mean()), 3)
        print(json.dumps(out), flush=True)
    del model, bank
    torch.cuda.empty_cache()
