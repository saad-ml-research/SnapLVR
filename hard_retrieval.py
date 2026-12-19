"""Does the model's latent encode the rotation, or only which shape is in the picture?
Retrieval of the right target strip (a) among all eval strips, (b) among strips of the same shape."""
import json, os, sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loop_train as lt

K, data_dir = 8, os.environ.get("DATA_DIR", "/workspace/data/tetris")
recs = json.load(open(os.path.join(data_dir, "eval.json")))
names = sorted({r["shape_C_name"] for r in recs})
shp = torch.tensor([names.index(r["shape_C_name"]) for r in recs])

for ckpt in sys.argv[1:]:
    model, processor = lt.load_model(ckpt, compute_dtype=torch.bfloat16, use_cache=True, attn_implementation="sdpa")
    lt.set_latent_tokens(processor, model, K)
    model.cuda().eval()
    coll = lt.Collator(processor, K)
    ds = lt.SFTTetrisDataset(os.path.join(data_dir, "eval.json"), processor)
    assert len(ds) == len(recs), (len(ds), len(recs))
    letters = torch.tensor(coll.letters, device=model.device)
    P, O, C = [], [], []
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=16, collate_fn=coll, num_workers=4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden, preds, oracle = lt.run(model, b, "own", K)
                idx = (b["ans_pos"].clamp(min=1) - 1).to(model.device)
                ar = torch.arange(len(idx), device=model.device)
                lg = model.lm_head(hidden[ar, idx].to(model.lm_head.weight.dtype)).float()[:, letters]
            C.append((lg.argmax(-1).cpu() == b["gold"]).float())
            P.append(preds.flatten(1).cpu()); O.append(oracle.flatten(1).cpu())
    Pm, Om, corr = torch.cat(P), torch.cat(O), torch.cat(C)
    N = Pm.shape[0]
    a = torch.arange(N)
    On = F.normalize(Om, dim=-1)
    same = (On @ On.T) > 0.9999                      # identical target strip
    same_shape = shp[:, None] == shp[None, :]
    mu = Om.mean(0, keepdim=True)
    S = F.normalize(Pm - mu, dim=-1) @ F.normalize(Om - mu, dim=-1).T
    top = S.argmax(-1)
    topw = S.masked_fill(~same_shape, float("-inf")).argmax(-1)
    hit_w = same[a, topw].float()
    chance_w = ((same & same_shape).float().sum(1) / same_shape.float().sum(1)).mean()
    print(json.dumps({
        "ckpt": ckpt, "n": N, "acc_own": round(float(corr.mean()), 3),
        "retrieval_all": round(float(same[a, top].float().mean()), 3),
        "chance_all": round(float(same.float().mean()), 3),
        "right_shape": round(float(same_shape[a, top].float().mean()), 3),
        "chance_shape": round(float(same_shape.float().mean()), 3),
        "retrieval_within_shape": round(float(hit_w.mean()), 3),
        "chance_within_shape": round(float(chance_w), 3),
        "acc_when_within_hit": round(float(corr[hit_w == 1].mean()), 3),
        "acc_when_within_miss": round(float(corr[hit_w == 0].mean()), 3),
    }), flush=True)
    del model
    torch.cuda.empty_cache()
