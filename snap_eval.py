"""Snap-to-dictionary: replace the model's own latents by the nearest TRAINING target strip, then let it answer."""
import json, os, sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loop_train as lt

K, data_dir = 8, os.environ.get("DATA_DIR", "/workspace/data/tetris")
real_alc = lt.apply_latent_compression

for ckpt in sys.argv[1:]:
    model, processor = lt.load_model(ckpt, compute_dtype=torch.bfloat16, use_cache=True, attn_implementation="sdpa")
    lt.set_latent_tokens(processor, model, K)
    model.cuda().eval()
    dev = model.device
    coll = lt.Collator(processor, K)
    letters = torch.tensor(coll.letters, device=dev)
    train_ds = lt.SFTTetrisDataset(os.path.join(data_dir, "train.json"), processor)
    eval_ds = lt.SFTTetrisDataset(os.path.join(data_dir, "eval.json"), processor)
    bank = []
    with torch.no_grad():
        for b in DataLoader(train_ds, batch_size=16, collate_fn=coll, num_workers=8):
            o = real_alc(model, latent_values=b["latent_values"].to(dev),
                         latent_grid_thw=b["latent_grid_thw"].to(dev), latent_size=K)
            bank.append(o.float().flatten(1))
    bank = torch.cat(bank)
    mean = bank.mean(0, keepdim=True)
    bank_n = F.normalize(bank - mean, dim=-1)
    print("dictionary:", tuple(bank.shape), flush=True)

    def answer_ok(hidden, b):
        idx = (b["ans_pos"].clamp(min=1) - 1).to(dev)
        ar = torch.arange(len(idx), device=dev)
        lg = model.lm_head(hidden[ar, idx].to(model.lm_head.weight.dtype)).float()[:, letters]
        return (lg.argmax(-1).cpu() == b["gold"]).float()

    own, snap, orc, hit = [], [], [], []
    with torch.no_grad():
        for b in DataLoader(eval_ds, batch_size=16, collate_fn=coll, num_workers=4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden, preds, oracle = lt.run(model, b, "own", K)
                own.append(answer_ok(hidden, b))
                hidden, _, _ = lt.run(model, b, "oracle", K)
                orc.append(answer_ok(hidden, b))
            q = F.normalize(preds.flatten(1) - mean, dim=-1)
            j = (q @ bank_n.T).argmax(-1)
            snapped = bank[j].view(len(j), K, -1)
            hit.append((F.cosine_similarity(snapped.flatten(1), oracle.flatten(1), dim=-1) > 0.9999).float().cpu())
            lt.apply_latent_compression = lambda *a, **k: snapped
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hidden, _, _ = lt.run(model, b, "oracle", K)
            finally:
                lt.apply_latent_compression = real_alc
            snap.append(answer_ok(hidden, b))
    own, snap, orc, hit = map(torch.cat, (own, snap, orc, hit))
    print(json.dumps({
        "ckpt": ckpt, "n": len(own), "acc_own": round(float(own.mean()), 3),
        "acc_snap": round(float(snap.mean()), 3), "acc_oracle": round(float(orc.mean()), 3),
        "snap_picks_right_target": round(float(hit.mean()), 3),
        "acc_snap_when_right": round(float(snap[hit == 1].mean()), 3) if hit.sum() > 0 else None,
        "acc_snap_when_wrong": round(float(snap[hit == 0].mean()), 3),
    }), flush=True)
    del model, bank, bank_n
    torch.cuda.empty_cache()
