"""Closed-loop training for latent visual reasoning on LanteRn-Tetris.

The released LanteRn recipe is teacher-forced: during training the latent slots are
filled with ORACLE latents (features of the ground-truth rotation strip), so the model
never consumes the latents it writes. Here the model can be fed its own latents during
training, with the answer loss back-propagating through them.

  --feed oracle      teacher forcing (the released recipe; control)
  --feed own         closed loop: own latents fed back, gradient flows through them
  --feed own_detach  own latents fed back, but no gradient through them (ablation)

Run from the LanteRn repo root with PYTHONPATH pointing at it, e.g.
  python /workspace/lvr-loop/loop_train.py --init /workspace/ckpt/lantern_tetris/checkpoint-0 \
      --data_dir /workspace/data/tetris --eval_only
"""
import argparse
import json
import math
import os
import random
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from torch.func import functional_call
from qwen_vl_utils import process_vision_info
from torch.utils.data import DataLoader, Subset

from src.datasets.sft_tetris_data import SFTTetrisDataset
from src.models import load_model
from src.models.utils import apply_latent_compression
from src.train import set_latent_tokens

SEP = "<|lvr_sep|>"


class StreamedAdamW:
    """AdamW (weight decay 0) for smaller GPUs. fp32 weights and moments live in CPU memory; each tensor visits
    the GPU only for its own update. Same arithmetic as clip_grad_norm_ followed by torch.optim.AdamW."""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.betas, self.eps, self.t = params, betas, eps, 0
        self.param_groups = [{"lr": lr}]
        pin = torch.cuda.is_available()
        self.w, self.m, self.v = [], [], []
        for p in params:
            for store, src in ((self.w, p.detach().float()), (self.m, None), (self.v, None)):
                x = torch.empty(p.shape, dtype=torch.float32)
                if pin:
                    try:
                        x = x.pin_memory()
                    except RuntimeError:  # pinned memory is limited on some machines; slower without it
                        pin = False
                store.append(x.zero_() if src is None else x.copy_(src))
        self.g = [torch.zeros(p.shape, dtype=torch.float32, device=p.device) for p in params]

    @torch.no_grad()
    def accumulate(self, alpha):
        for p, g in zip(self.params, self.g):
            if p.grad is not None:
                g.add_(p.grad, alpha=alpha)
                p.grad = None

    @torch.no_grad()
    def step(self, max_norm, lr):
        self.t += 1
        (b1, b2), t = self.betas, self.t
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in self.g]))
        clip = torch.clamp(max_norm / (norm + 1e-6), max=1.0)
        for p, g, W, M, V in zip(self.params, self.g, self.w, self.m, self.v):
            g.mul_(clip)
            w, m, v = (x.to(p.device, non_blocking=True) if p.is_cuda else x for x in (W, M, V))
            m.lerp_(g, 1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            denom = (v.sqrt() / math.sqrt(1 - b2 ** t)).add_(self.eps)
            w.addcdiv_(m, denom, value=-lr / (1 - b1 ** t))
            p.copy_(w)
            if p.is_cuda:
                W.copy_(w); M.copy_(m); V.copy_(v)
            g.zero_()
        return float(norm)


def _find(seq, sub):
    for i in range(len(seq) - len(sub) + 1):
        if seq[i : i + len(sub)] == sub:
            return i
    return -1


class Collator:
    """Builds two views of each batch:
    - 'orig_*': right-padded, exactly what the LanteRn collate produces (used for the self-test);
    - aligned: every sample is left-padded so <|lvr_start|> sits in column P-1 and the K latent
      slots sit in columns P..P+K-1 for the whole batch. That lets the latent steps run batched.
    """

    def __init__(self, processor, K, supervise_eos=True):
        self.p, self.K, self.supervise_eos = processor, K, supervise_eos
        tok = processor.tokenizer
        self.assistant_start = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.im_end = tok.convert_tokens_to_ids("<|im_end|>")
        self.pad = tok.pad_token_id
        paren = tok.encode(" (", add_special_tokens=False)
        letters = [tok.encode(c, add_special_tokens=False) for c in "abcd"]
        assert len(paren) == 1 and all(len(x) == 1 for x in letters), "unexpected tokenization of ' (' or a-d"
        self.paren, self.letters = paren[0], [x[0] for x in letters]

    def __call__(self, samples):
        p, K = self.p, self.K
        tok = p.tokenizer
        convs = [s[:2] for s in samples]
        strips = [s[2]["content"][0]["image"] for s in samples]

        text = p.apply_chat_template(convs, tokenize=False)
        text = [t.replace(SEP, SEP * K, 1) for t in text]
        images, videos = process_vision_info(convs)
        tok.padding_side = "right"
        enc = p(text=text, images=images, videos=videos, return_tensors="pt", padding=True)

        # Oracle strips, processed the same way as in the LanteRn collate.
        lat_msgs = [{"role": "assistant", "content": [{"type": "image", "image": im}]} for im in strips]
        lat_text = p.apply_chat_template(lat_msgs, tokenize=False)
        lat_images, _ = process_vision_info(lat_msgs)
        lat = p(text=lat_text, images=lat_images, padding=True, return_tensors="pt")

        ids, am = enc["input_ids"], enc["attention_mask"]
        B = ids.shape[0]
        labels = torch.full_like(ids, -100)
        for i, row in enumerate(ids.tolist()):
            ts = _find(row, self.assistant_start)
            assert ts != -1, "assistant turn not found"
            s = ts + len(self.assistant_start)
            e = row.index(self.im_end, s)
            end = e + 1 if self.supervise_eos else e
            labels[i, s:end] = ids[i, s:end]
        labels[ids == p.lvr_sep_id] = -100

        pre, rest = [], []
        for i in range(B):
            n = int(am[i].sum())
            r, lab = ids[i, :n], labels[i, :n]
            pos = (r == p.lvr_start_id).nonzero()
            assert pos.numel() == 1, "expected exactly one <|lvr_start|>"
            q = int(pos[0])
            assert bool((r[q + 1 : q + 1 + K] == p.lvr_sep_id).all()) and int(r[q + 1 + K]) == p.lvr_end_id
            pre.append((r[: q + 1], lab[: q + 1]))
            rest.append((r[q + 1 :], lab[q + 1 :]))
        P = max(len(a) for a, _ in pre)
        T = P + max(len(a) for a, _ in rest)
        a_ids = torch.full((B, T), self.pad, dtype=ids.dtype)
        a_lab = torch.full((B, T), -100, dtype=ids.dtype)
        a_am = torch.zeros((B, T), dtype=am.dtype)
        ans_pos = torch.full((B,), -1, dtype=torch.long)
        gold = torch.full((B,), -1, dtype=torch.long)
        for i in range(B):
            (x, lx), (y, ly) = pre[i], rest[i]
            a_ids[i, P - len(x) : P], a_lab[i, P - len(x) : P] = x, lx
            a_ids[i, P : P + len(y)], a_lab[i, P : P + len(y)] = y, ly
            a_am[i, P - len(x) : P + len(y)] = 1
            row = a_ids[i].tolist()
            for t in range(P + K, T - 1):  # first "(letter" after the latent block
                if row[t] == self.paren and row[t + 1] in self.letters:
                    ans_pos[i], gold[i] = t + 1, self.letters.index(row[t + 1])
                    break
        return {
            "ids": a_ids, "am": a_am, "labels": a_lab, "P": P, "ans_pos": ans_pos, "gold": gold,
            "orig_ids": ids, "orig_am": am, "orig_labels": labels,
            "pixel_values": enc["pixel_values"], "image_grid_thw": enc["image_grid_thw"],
            "latent_values": lat["pixel_values"], "latent_grid_thw": lat["image_grid_thw"],
        }


def _latent_only_cache(cache, P):
    """Copy of the KV cache in which everything before the latent slots is cut from the graph,
    so a loss computed after the latents can only send gradient back through the latents."""
    from transformers import DynamicCache
    new = DynamicCache()
    layers = getattr(cache, "layers", None)
    n = len(layers) if layers is not None else len(cache.key_cache)
    for i in range(n):
        k, v = (layers[i].keys, layers[i].values) if layers is not None else (cache.key_cache[i], cache.value_cache[i])
        new.update(torch.cat([k[:, :, :P].detach(), k[:, :, P:]], 2), torch.cat([v[:, :, :P].detach(), v[:, :, P:]], 2), i)
    return new


def run(model, b, feed, K, grad_scale=1.0, critic=False, latents_only=False, given=None):
    """One pass with the K latent slots filled according to `feed`.
    Returns hidden [B,T,D] (last layer), preds [B,K,D] (what the model wrote), oracle [B,K,D]."""
    dev = model.device
    ids, am, P = b["ids"].to(dev), b["am"].to(dev), b["P"]
    grid = b["image_grid_thw"].to(dev)
    emb = model.get_input_embeddings()(ids)
    with torch.no_grad():
        img = torch.cat(model.get_image_features(b["pixel_values"].to(dev), grid), 0)
        oracle = apply_latent_compression(
            model, latent_values=b["latent_values"].to(dev), latent_grid_thw=b["latent_grid_thw"].to(dev), latent_size=K
        ).float()
        pos, _ = model.model.get_rope_index(ids, grid, None, second_per_grid_ts=None, attention_mask=am)
    mask = (ids == model.config.image_token_id).unsqueeze(-1).expand_as(emb)
    emb = emb.masked_scatter(mask, img.to(emb.dtype))
    lm = model.language_model
    full = bool(am.all())  # no padding (always true at batch size 1): skip the explicit mask, far less memory

    def seg(x, a, z, cache):
        out = lm(
            inputs_embeds=x, attention_mask=None if full else am[:, :z], position_ids=pos[:, :, a:z],
            past_key_values=cache, use_cache=True, return_dict=True,
        )
        return out.last_hidden_state, out.past_key_values

    h, cache = seg(emb[:, :P], 0, P, None)  # prefix; its last column is <|lvr_start|>
    hs, preds = [h], []
    z = h[:, -1]
    for k in range(K):
        preds.append(z)  # the model's k-th latent = hidden state at the previous position
        if feed == "own":
            x = z if grad_scale == 1.0 else z.detach() + grad_scale * (z - z.detach())
        elif feed == "own_detach":
            x = z.detach()
        elif feed == "oracle":
            x = oracle[:, k]
        elif feed == "zeros":
            x = torch.zeros_like(z)
        elif feed == "given":  # any latents: [B,K,D], or [1,K,D] for the same ones in every question
            x = given[:, k].expand(ids.shape[0], -1)
        else:
            raise ValueError(feed)
        h, cache = seg(x[:, None, :].to(emb.dtype), P + k, P + k + 1, cache)
        hs.append(h)
        z = h[:, -1]
    if latents_only:  # nothing after the slots is needed when there is no answer loss
        return None, torch.stack(preds, 1).float(), oracle
    if critic:
        # Reader as a frozen critic: its weights and the prefix are held fixed for this segment,
        # so the answer loss reaches the trainable weights only through the latent slots.
        frozen = {n_: p_.detach() for n_, p_ in lm.named_parameters()}
        out = functional_call(lm, frozen, args=(), kwargs=dict(
            inputs_embeds=emb[:, P + K :].detach(), attention_mask=None if full else am,
            position_ids=pos[:, :, P + K :], past_key_values=_latent_only_cache(cache, P),
            use_cache=True, return_dict=True))
        h = out.last_hidden_state
    else:
        h, _ = seg(emb[:, P + K :], P + K, ids.shape[1], cache)
    hs.append(h)
    hidden = torch.cat([t.float() for t in hs], 1)
    return hidden, torch.stack(preds, 1).float(), oracle


@torch.no_grad()
def build_bank(model, ds, coll, K, workers, bs=16):
    """Oracle latents for the whole training set, mean-removed and normalised. Used as negatives."""
    out = []
    for b in DataLoader(ds, batch_size=bs, collate_fn=coll, num_workers=workers):
        o = apply_latent_compression(
            model, latent_values=b["latent_values"].to(model.device),
            latent_grid_thw=b["latent_grid_thw"].to(model.device), latent_size=K)
        out.append(o.float().flatten(1))
    bank = torch.cat(out)
    mean = bank.mean(0, keepdim=True)
    return F.normalize(bank - mean, dim=-1), mean


def nce_loss(preds, oracle, bank_n, mean, tau):
    """The predicted latent block must be closer to its own oracle than to any other strip's oracle.
    The shared average component is removed first, so only the sample-specific part counts."""
    q = F.normalize(preds.flatten(1) - mean, dim=-1)
    t = F.normalize(oracle.flatten(1) - mean, dim=-1)
    pos = (q * t).sum(-1, keepdim=True) / tau
    neg = (q @ bank_n.T) / tau
    neg = neg.masked_fill((t @ bank_n.T) > 0.999, float("-inf"))  # identical strips are not negatives
    return (torch.logsumexp(torch.cat([pos, neg], 1), 1) - pos.squeeze(1)).mean()


class WithIndex(torch.utils.data.Dataset):
    """Adds the position of each question, so its labels can be looked up during training."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i], i


class IndexCollator:
    def __init__(self, coll):
        self.coll = coll

    def __call__(self, items):
        return {**self.coll([x for x, _ in items]), "index": [i for _, i in items]}


def letter_loss(model, hidden, ans_pos, target):
    """Cross-entropy on the first answer letter after the latents. target: token ids, -100 = skip this question."""
    ar = torch.arange(hidden.shape[0], device=hidden.device)
    idx = (ans_pos.clamp(min=1) - 1).to(hidden.device)
    lg = model.lm_head(hidden[ar, idx].to(model.lm_head.weight.dtype)).float()
    keep = target != -100
    return F.cross_entropy(lg[keep], target[keep]) if bool(keep.any()) else lg.sum() * 0.0


@torch.no_grad()
def shown_letters(preds, bank_n, mean, keys, labels, letters):
    """The option that each question's written latents show: nearest strip -> its final orientation -> that option.
    Not the true answer. -100 if the nearest strip is another shape, so that no option matches."""
    near = (F.normalize(preds.flatten(1) - mean, dim=-1) @ bank_n.T).argmax(-1).tolist()
    out = []
    for j, x in zip(near, labels):
        shape, start, step = keys[j][:3]
        out.append(letters[x["letter"][(start + step) % 4]] if shape == x["shape"] else -100)
    return torch.tensor(out, device=preds.device)


def other_rotation(keys_at, Z, items, letters, K, rng):
    """For each question: oracle latents of its own shape, start and colour under a rotation the text does NOT state,
    and the option those latents show. The picture and the text now point to a wrong answer; only the latents are right."""
    rows, target = [], []
    for x, colour in items:
        step = rng.choice([k for k in (1, 2, 3) if k != x["step"]])
        rows.append(keys_at[(x["shape"], x["start"], step, colour)])
        target.append(letters[x["letter"][(x["start"] + step) % 4]])
    return Z[rows].view(len(rows), K, -1), torch.tensor(target, device=Z.device)


def ce_from_hidden(model, hidden, labels):
    tgt = labels[:, 1:]
    sel = tgt != -100
    logits = model.lm_head(hidden[:, :-1][sel].to(model.lm_head.weight.dtype))
    return F.cross_entropy(logits.float(), tgt[sel])


@torch.no_grad()
def evaluate(model, loader, K, letters, feeds=("own", "oracle"), given=None):
    """Answer accuracy with the reasoning text teacher-forced: is the first option letter after the
    latent block the right one? Fast proxy for the generation-based eval. Plus latent diagnostics."""
    model.eval()
    correct = {f: 0 for f in feeds}
    n, P_all, O_all = 0, [], []
    lt = torch.tensor(letters, device=model.device)
    for b in loader:
        ok = b["ans_pos"] >= 0
        idx = (b["ans_pos"].clamp(min=1) - 1).to(model.device)
        gold = b["gold"].to(model.device)
        ar = torch.arange(len(idx), device=model.device)
        for f in feeds:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden, preds, oracle = run(model, b, f, K, given=given)
                lg = model.lm_head(hidden[ar, idx].to(model.lm_head.weight.dtype)).float()[:, lt]
            correct[f] += int(((lg.argmax(-1) == gold) & ok.to(model.device)).sum())
            if f == "own":
                P_all.append(preds.flatten(1).cpu())
                O_all.append(oracle.flatten(1).cpu())
        n += int(ok.sum())
    out = {f"acc_{f}": correct[f] / max(n, 1) for f in feeds}
    out["n"] = n
    if P_all:
        Pm, Om = torch.cat(P_all), torch.cat(O_all)
        Pn, On = F.normalize(Pm, dim=-1), F.normalize(Om, dim=-1)
        N = Pn.shape[0]
        off = ~torch.eye(N, dtype=torch.bool)
        same = (On @ On.T) > 0.9999  # samples that share an identical strip
        top = (Pn @ On.T).argmax(-1)
        mu = Om.mean(0, keepdim=True)
        top_c = (F.normalize(Pm - mu, dim=-1) @ F.normalize(Om - mu, dim=-1).T).argmax(-1)
        out.update({
            "cos_pred_oracle": float((Pn * On).sum(-1).mean()),
            # question-specific part only (mean oracle removed): direction and size against the own oracle
            "cos_specific": float(F.cosine_similarity(Pm - mu, Om - mu, dim=-1).mean()),
            "size_specific": float(((Pm - mu).norm(dim=-1).mean() / (Om - mu).norm(dim=-1).mean())),
            "sim_within_pred": float((Pn @ Pn.T)[off].mean()),
            "sim_within_oracle": float((On @ On.T)[off].mean()),
            "retrieval_at1": float(same[torch.arange(N), top].float().mean()),
            "retrieval_chance": float(same.float().mean()),
            "retrieval_centered_at1": float(same[torch.arange(N), top_c].float().mean()),
        })
    torch.cuda.empty_cache()
    model.train()
    return out


@torch.no_grad()
def selftest(model, loader, K, n_batches=2):
    """Teacher-forced loss from this script's segmented, cached forward must match the loss from
    LanteRn's own single-pass forward on the same batch."""
    model.eval()
    for i, b in enumerate(loader):
        if i >= n_batches:
            break
        dev = model.device
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden, preds, oracle = run(model, b, "oracle", K)
            ours = ce_from_hidden(model, hidden, b["labels"].to(dev))
            ref = model(
                input_ids=b["orig_ids"].to(dev), attention_mask=b["orig_am"].to(dev),
                pixel_values=b["pixel_values"].to(dev), image_grid_thw=b["image_grid_thw"].to(dev),
                latent_values=b["latent_values"].to(dev), latent_grid_thw=b["latent_grid_thw"].to(dev),
                labels=b["orig_labels"].to(dev), return_dict=True,
            )
        print(f"[selftest] batch {i}: LanteRn forward CE = {float(ref.loss):.4f} | this script CE = {float(ours):.4f} "
              f"| latent MSE = {float(F.mse_loss(preds, oracle)):.4f}", flush=True)
    model.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="checkpoint dir or HF model id to start from")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="/workspace/runs/debug")
    ap.add_argument("--feed", default="own", choices=["own", "own_detach", "oracle", "critic", "zeros", "average"])
    ap.add_argument("--lam", type=float, default=1.0, help="critic mode: weight of the own-latent answer loss")
    ap.add_argument("--gamma_own", type=float, default=1.0, help="critic mode: MSE weight on free-running latents (1: Stage 1; 100: landing on the oracle)")
    ap.add_argument("--beta", type=float, default=0.0, help="critic mode: weight of the contrastive latent loss")
    ap.add_argument("--bank", default="data", choices=["data", "palette"],
                    help="contrastive bank: the training questions, or every strip once in every colour")
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--latent_size", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=0.05, help="weight of the latent MSE loss")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max_train", type=int, default=4000)
    ap.add_argument("--micro_bs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=32)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--latent_grad_scale", type=float, default=1.0,
                    help="scale of the gradient flowing back through fed-back latents (feed=own)")
    ap.add_argument("--n_eval", type=int, default=200)
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--eval_every", type=int, default=50, help="in optimizer steps")
    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offload", default="auto", choices=["auto", "on", "off"],
                    help="keep the optimizer in CPU memory (auto: on for GPUs under 70 GB)")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--save_every", type=int, default=0, help="also save after every N optimizer steps (0: only at the end)")
    ap.add_argument("--read_oracle", type=float, default=0.0, help="extra weight on the answer letter, oracle latents in the slots")
    ap.add_argument("--read_own", type=float, default=0.0,
                    help="train the model to answer from its own latents: weight of the letter that these latents show (needs --bank palette)")
    ap.add_argument("--read_swap", type=float, default=0.0,
                    help="weight of the letter shown by oracle latents of a rotation the text does not state (needs --bank palette)")
    ap.add_argument("--eval_extra", default="", help="another question file, scored once at the end")
    ap.add_argument("--no_save", action="store_true")
    args = ap.parse_args()
    K = args.latent_size
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    # bf16 model for the forward/backward; fp32 master copies of the trainable weights for AdamW
    # (updating bf16 weights directly would round small updates away).
    model, processor = load_model(args.init, compute_dtype=torch.bfloat16, use_cache=True, attn_implementation="sdpa")
    set_latent_tokens(processor, model, K)
    model.cuda()
    for p_ in model.visual.parameters():
        p_.requires_grad_(False)

    coll = Collator(processor, K)
    eval_ds = SFTTetrisDataset(os.path.join(args.data_dir, "eval.json"), processor)
    eval_ds = Subset(eval_ds, range(min(args.n_eval, len(eval_ds))))
    eval_loader = DataLoader(eval_ds, batch_size=args.eval_bs, collate_fn=coll, num_workers=args.workers)

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "log.jsonl")

    def log(rec):
        print(json.dumps(rec), flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    if args.eval_only:
        selftest(model, eval_loader, K)
        log({"step": 0, "init": args.init, **evaluate(model, eval_loader, K, coll.letters, ("own", "oracle", "zeros"))})
        return

    train_ds = SFTTetrisDataset(os.path.join(args.data_dir, "train.json"), processor, max_samples=args.max_train)
    assert args.read_own == 0 or (args.bank == "palette" and args.beta > 0 and args.feed == "critic"), "--read_own needs critic mode with --bank palette"
    loader = DataLoader(WithIndex(train_ds), batch_size=args.micro_bs, shuffle=True, collate_fn=IndexCollator(coll),
                        num_workers=args.workers, drop_last=True)
    bank_n = bank_mean = None
    if args.beta > 0 or args.feed == "average" or args.read_swap > 0:
        model.eval()
        if args.bank == "palette":
            import palette
            import tetris_keys
            recs, labels = tetris_keys.load(os.path.join(args.data_dir, "train.json"))
            bank_keys, Z = palette.build(model, processor, apply_latent_compression, recs, labels, args.data_dir, K)
            bank_mean = Z.mean(0, keepdim=True)
            bank_n = F.normalize(Z - bank_mean, dim=-1)
            keys_at = {k: i for i, k in enumerate(bank_keys)}
            items = [(x, r.get("color_owner", x["shape"])) for x, r in zip(labels, recs)]
            swap_rng = random.Random(args.seed)
        else:
            bank_n, bank_mean = build_bank(model, train_ds, coll, K, args.workers)
        print("contrastive bank:", tuple(bank_n.shape), flush=True)
    given = None
    feeds = ("own", "oracle", "zeros") if args.feed == "zeros" else ("own", "oracle")
    if args.feed == "average" or args.read_swap > 0:  # also report the accuracy with latents that say nothing about the question
        assert args.bank == "palette" or args.read_swap == 0, "--read_swap needs --bank palette"
        given, feeds = bank_mean.view(1, K, -1), ("own", "oracle", "given")
    params = [p_ for p_ in model.parameters() if p_.requires_grad]
    offload = args.offload == "on" or (
        args.offload == "auto" and torch.cuda.get_device_properties(0).total_memory < 70e9)
    print("optimizer in CPU memory:", offload, flush=True)
    if offload:
        streamed, masters = StreamedAdamW(params, args.lr), []
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=args.lr)  # only carries the lr schedule
    else:
        masters = [torch.nn.Parameter(p_.detach().float().clone()) for p_ in params]
        for m_ in masters:
            m_.grad = torch.zeros_like(m_)
        opt = torch.optim.AdamW(masters, lr=args.lr, weight_decay=0.0)
    total = max(1, int(args.epochs * len(loader)) // args.accum)
    warm = max(1, int(args.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    )
    log({"config": vars(args), "optimizer_steps": total, "trainable_params_B": sum(p_.numel() for p_ in params) / 1e9})
    log({"step": 0, **evaluate(model, eval_loader, K, coll.letters, feeds, given)})

    model.train()
    step, it, t0 = 0, 0, time.time()
    agg = {"loss": 0.0, "ce": 0.0, "mse": 0.0, "cos": 0.0, "norm": 0.0, "ce_own": 0.0, "mse_own": 0.0, "nce": 0.0,
           "read_oracle": 0.0, "read_own": 0.0, "read_swap": 0.0, "shown_is_true": 0.0}
    done = False
    while not done:
        for b in loader:
            base_feed = {"critic": "oracle", "average": "given"}.get(args.feed, args.feed)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden, preds, oracle = run(model, b, base_feed, K, args.latent_grad_scale, given=given)
                ce = ce_from_hidden(model, hidden, b["labels"].to(model.device))
            mse = F.mse_loss(preds, oracle)
            loss = ce + args.gamma * mse
            if args.read_oracle > 0:
                truth = torch.tensor([coll.letters[g] for g in b["gold"].tolist()], device=model.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ro = letter_loss(model, hidden, b["ans_pos"], truth)
                loss = loss + args.read_oracle * ro
                agg["read_oracle"] += ro.item() / args.accum
            if args.beta > 0 and args.feed != "critic":
                nce1 = nce_loss(preds, oracle, bank_n, bank_mean, args.tau)
                loss = loss + args.beta * nce1
                agg["nce"] += nce1.item() / args.accum
            loss.backward()
            if args.feed == "critic":
                # Second pass: the model's own latents, with the reader frozen. Only the latents can change.
                del hidden, preds
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hidden, preds, _ = run(model, b, "own", K, args.latent_grad_scale, critic=True, latents_only=args.lam == 0)
                    if args.lam == 0:
                        ce_own = preds.new_zeros(())
                    else:
                        ar = torch.arange(hidden.shape[0], device=hidden.device)
                        idx = (b["ans_pos"].clamp(min=1) - 1).to(hidden.device)
                        w = model.lm_head.weight.detach()
                        lg = F.linear(hidden[ar, idx].to(w.dtype), w).float()
                        ce_own = F.cross_entropy(lg, b["ids"].to(hidden.device)[ar, idx + 1])
                mse_own = F.mse_loss(preds, oracle)
                nce = nce_loss(preds, oracle, bank_n, bank_mean, args.tau) if args.beta > 0 else mse_own.new_zeros(())
                (args.lam * ce_own + args.gamma_own * mse_own + args.beta * nce).backward()
                agg["nce"] += nce.item() / args.accum
                agg["ce_own"] += ce_own.item() / args.accum
                agg["mse_own"] += mse_own.item() / args.accum
                if args.read_own > 0:
                    # Third pass: answer from its own latents. The latents are fixed here; the label is what they show.
                    target = shown_letters(preds, bank_n, bank_mean, bank_keys, [labels[i] for i in b["index"]], coll.letters)
                    truth = torch.tensor([coll.letters[g] for g in b["gold"].tolist()], device=model.device)
                    agg["shown_is_true"] += (target == truth).float().mean().item() / args.accum
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        h3, _, _ = run(model, b, "own_detach", K)
                        rw = letter_loss(model, h3, b["ans_pos"], target)
                    (args.read_own * rw).backward()
                    agg["read_own"] += rw.item() / args.accum
                    del h3
            if args.read_swap > 0:
                # Latents that contradict the picture and the text: answering from anything but the latents is now wrong.
                zs, target = other_rotation(keys_at, Z, [items[i] for i in b["index"]], coll.letters, K, swap_rng)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h4, _, _ = run(model, b, "given", K, given=zs)
                    sw = letter_loss(model, h4, b["ans_pos"], target)
                (args.read_swap * sw).backward()
                agg["read_swap"] += sw.item() / args.accum
                del h4
            if offload:
                streamed.accumulate(1.0 / args.accum)
            for p_, m_ in zip(params, masters):  # accumulate in fp32
                if p_.grad is not None:
                    m_.grad.add_(p_.grad, alpha=1.0 / args.accum)
                    p_.grad = None
            agg["loss"] += loss.item() / args.accum
            agg["ce"] += ce.item() / args.accum
            agg["mse"] += mse.item() / args.accum
            agg["cos"] += F.cosine_similarity(preds, oracle, dim=-1).mean().item() / args.accum
            agg["norm"] += preds.norm(dim=-1).mean().item() / args.accum
            it += 1
            if it % args.accum:
                continue
            if offload:
                gnorm = streamed.step(1.0, sched.get_last_lr()[0])
            else:
                gnorm = float(torch.nn.utils.clip_grad_norm_(masters, 1.0))
            opt.step()
            sched.step()
            with torch.no_grad():
                for p_, m_ in zip(params, masters):
                    p_.copy_(m_)
                    m_.grad.zero_()
            step += 1
            if step % args.log_every == 0 or step == 1:
                log({"step": step, **{k: round(v, 4) for k, v in agg.items()}, "gnorm": round(gnorm, 2), "lr": sched.get_last_lr()[0],
                     "min_elapsed": round((time.time() - t0) / 60, 1),
                     "gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)})
            agg = {k: 0.0 for k in agg}
            if step % args.eval_every == 0 or step == total:
                log({"step": step, **evaluate(model, eval_loader, K, coll.letters, feeds, given)})
            if args.save_every and step % args.save_every == 0 and step < total and not args.no_save:
                part = os.path.join(args.out_dir, f"checkpoint-{step}")
                model.save_pretrained(part)
                processor.save_pretrained(part)
                print("saved", part, flush=True)
            if step >= total:
                done = True
                break

    if args.eval_extra:
        extra = DataLoader(SFTTetrisDataset(args.eval_extra, processor), batch_size=args.eval_bs, collate_fn=coll, num_workers=args.workers)
        log({"extra": args.eval_extra, **evaluate(model, extra, K, coll.letters, feeds, given)})
    if not args.no_save:
        d = os.path.join(args.out_dir, f"checkpoint-{step}")
        model.save_pretrained(d)
        try:
            processor.save_pretrained(d)
        except Exception as e:  # fall back to saving the parts
            print("processor.save_pretrained failed:", e)
            processor.tokenizer.save_pretrained(d)
            processor.image_processor.save_pretrained(d)
        print("saved", d)


if __name__ == "__main__":
    main()
