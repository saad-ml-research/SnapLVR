"""Paper-folding dataset in the LanteRn-Tetris record format.

A square sheet (N x N cells) is folded once or twice (each fold halves it), holes are punched
through all layers, and the question asks which option shows the sheet fully unfolded.
The intermediate ("mental") image is a strip that unfolds the sheet step by step.

Outputs, relative to --output_dir:
  train.json, eval.json, images/                 seen fold+punch configurations
  held_out/held_out.json, held_out/images/        configurations never used in training

The strip is drawn in one fixed paper colour, while the question uses a random colour and random
distractors, so the same strip is the target of many different questions (as in Tetris).

Needs only Pillow.  Example:
  python gen_paperfold.py --output_dir /workspace/data/paperfold
"""
import argparse
import itertools
import json
import os
import random

from PIL import Image, ImageDraw, ImageFont

BG = (18, 18, 22)
GHOST = (70, 70, 86)
TEXT = (210, 210, 220)
ACCENT = (140, 170, 200)
STRIP_PAPER = (226, 226, 232)
PALETTE = [(231, 111, 81), (244, 162, 97), (233, 196, 106), (42, 157, 143), (86, 180, 233),
           (155, 114, 203), (224, 122, 176), (144, 190, 109)]
DIRS = {"L": "the left half is folded over onto the right half",
        "R": "the right half is folded over onto the left half",
        "T": "the top half is folded down onto the bottom half",
        "B": "the bottom half is folded up onto the top half"}


def font(size):
    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), size)
    except Exception:
        return ImageFont.load_default()


# ── geometry ────────────────────────────────────────────────────────────────
def fold(region, d):
    """region = (r0, r1, c0, c1), half-open.  Returns (new_region, line) or None if it cannot halve."""
    r0, r1, c0, c1 = region
    if d in "LR":
        w = c1 - c0
        if w % 2:
            return None
        m = c0 + w // 2
        return ((r0, r1, m, c1) if d == "L" else (r0, r1, c0, m)), ("v", m)
    h = r1 - r0
    if h % 2:
        return None
    m = r0 + h // 2
    return ((m, r1, c0, c1) if d == "T" else (r0, m, c0, c1)), ("h", m)


def mirror(cell, line):
    r, c = cell
    axis, m = line
    return (r, 2 * m - 1 - c) if axis == "v" else (2 * m - 1 - r, c)


def simulate(N, seq):
    """Regions before each fold (plus the final one) and the fold lines."""
    regions, lines = [(0, N, 0, N)], []
    for d in seq:
        out = fold(regions[-1], d)
        if out is None:
            return None
        regions.append(out[0]); lines.append(out[1])
    return regions, lines


def unfold_states(punched, regions, lines):
    """[(region, holes)] from fully folded to fully unfolded."""
    holes = set(punched)
    states = [(regions[-1], frozenset(holes))]
    for k in range(len(lines) - 1, -1, -1):
        holes |= {mirror(h, lines[k]) for h in holes}
        states.append((regions[k], frozenset(holes)))
    return states


def cells_of(region):
    r0, r1, c0, c1 = region
    return [(r, c) for r in range(r0, r1) for c in range(c0, c1)]


def distractors(N, punched, regions, lines, correct, rng):
    """Plausible wrong unfoldings: no/partial unfolding, sliding instead of mirroring, a hole off by one."""
    inb = lambda s: all(0 <= r < N and 0 <= c < N for r, c in s)
    cands = [frozenset(punched)]
    for keep in itertools.product([0, 1, 2], repeat=len(lines)):  # 0 skip, 1 mirror, 2 slide
        if all(k == 1 for k in keep):
            continue
        holes = set(punched)
        for k in range(len(lines) - 1, -1, -1):
            axis, m = lines[k]
            r0, r1, c0, c1 = regions[k + 1]
            if keep[k] == 1:
                holes |= {mirror(h, lines[k]) for h in holes}
            elif keep[k] == 2:
                if axis == "v":
                    w = c1 - c0
                    dc = -w if c0 == m else w
                    holes |= {(r, c + dc) for r, c in holes}
                else:
                    hgt = r1 - r0
                    dr = -hgt if r0 == m else hgt
                    holes |= {(r + dr, c) for r, c in holes}
        cands.append(frozenset(holes))
    for h in sorted(correct):  # one hole moved to a neighbouring empty cell
        for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            n = (h[0] + dr, h[1] + dc)
            if n not in correct and 0 <= n[0] < N and 0 <= n[1] < N:
                cands.append(frozenset(correct - {h} | {n}))
    uniq = []
    for s in cands:
        if s and s != correct and inb(s) and s not in uniq:
            uniq.append(s)
    structural = uniq[: 3 ** len(lines)]
    rest = uniq[len(structural):]
    rng.shuffle(structural); rng.shuffle(rest)
    picks = (structural[:2] + rest)[:3] if len(rest) else structural[:3]
    if len(picks) < 3:
        picks = (structural + rest)[:3]
    assert len(picks) == 3, "not enough distractors"
    return picks


# ── drawing ─────────────────────────────────────────────────────────────────
def dashed(draw, p0, p1, fill, width=2, dash=7, gap=5):
    (x0, y0), (x1, y1) = p0, p1
    length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    if length == 0:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    t = 0.0
    while t < length:
        e = min(t + dash, length)
        draw.line([(x0 + ux * t, y0 + uy * t), (x0 + ux * e, y0 + uy * e)], fill=fill, width=width)
        t += dash + gap


def arrow(draw, p0, p1, fill, width=3, head=9):
    (x0, y0), (x1, y1) = p0, p1
    draw.line([p0, p1], fill=fill, width=width)
    length = max(1e-6, ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    left = (x1 - ux * head - uy * head * 0.6, y1 - uy * head + ux * head * 0.6)
    right = (x1 - ux * head + uy * head * 0.6, y1 - uy * head - ux * head * 0.6)
    draw.polygon([p1, left, right], fill=fill)


def draw_sheet(N, region, holes, color, cell, margin=8, hint=None):
    """One panel: ghost outline of the full sheet, the visible region in colour, punched holes.
    hint = (direction, line) draws the next fold as a dashed line with an arrow."""
    side = N * cell + 2 * margin
    img = Image.new("RGB", (side, side), BG)
    d = ImageDraw.Draw(img)
    X = lambda c: margin + c * cell
    for a, b in (((0, 0), (0, N)), ((0, N), (N, N)), ((N, N), (N, 0)), ((N, 0), (0, 0))):
        dashed(d, (X(a[1]), X(a[0])), (X(b[1]), X(b[0])), GHOST, width=1)
    r0, r1, c0, c1 = region
    d.rectangle([X(c0), X(r0), X(c1), X(r1)], fill=color)
    grid = tuple(max(0, v - 45) for v in color)
    for r in range(r0, r1 + 1):
        d.line([(X(c0), X(r)), (X(c1), X(r))], fill=grid, width=1)
    for c in range(c0, c1 + 1):
        d.line([(X(c), X(r0)), (X(c), X(r1))], fill=grid, width=1)
    rad = cell * 0.30
    for r, c in holes:
        cx, cy = X(c) + cell / 2, X(r) + cell / 2
        d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=BG, outline=(0, 0, 0), width=max(1, cell // 12))
    if hint is not None:
        direction, (axis, m) = hint
        if axis == "v":
            dashed(d, (X(m), X(r0) - 5), (X(m), X(r1) + 5), (255, 255, 255), width=2)
            y = (X(r0) + X(r1)) / 2
            q = (c1 - c0) / 4 * cell
            a, b = (X(m) - q, y), (X(m) + q, y)
            arrow(d, a, b, (20, 20, 24)) if direction == "L" else arrow(d, b, a, (20, 20, 24))
        else:
            dashed(d, (X(c0) - 5, X(m)), (X(c1) + 5, X(m)), (255, 255, 255), width=2)
            x = (X(c0) + X(c1)) / 2
            q = (r1 - r0) / 4 * cell
            a, b = (x, X(m) - q), (x, X(m) + q)
            arrow(d, a, b, (20, 20, 24)) if direction == "T" else arrow(d, b, a, (20, 20, 24))
    return img


def row_of(panels, gap, labels=None, total_w=None, pad=0):
    """Panels left to right with arrows between them, optionally a small label above each arrow."""
    w = sum(p.width for p in panels) + gap * (len(panels) - 1)
    h = max(p.height for p in panels)
    W = total_w or (w + 2 * pad)
    img = Image.new("RGB", (W, h), BG)
    d = ImageDraw.Draw(img)
    x = (W - w) // 2
    f = font(14)
    for i, p in enumerate(panels):
        img.paste(p, (x, (h - p.height) // 2))
        x += p.width
        if i < len(panels) - 1:
            arrow(d, (x + 8, h // 2), (x + gap - 8, h // 2), ACCENT, width=3, head=10)
            if labels:
                tw = d.textlength(labels[i], font=f)
                d.text((x + (gap - tw) / 2, h // 2 - 26), labels[i], fill=TEXT, font=f)
            x += gap
    return img


def render_question(N, seq, regions, lines, punched, options, color):
    cell, opt_cell, PAD, GAP = 24, 21, 18, 50
    panels = []
    for k, region in enumerate(regions):
        last = k == len(regions) - 1
        panels.append(draw_sheet(N, region, punched if last else (), color, cell,
                                 hint=None if last else (seq[k], lines[k])))
    opt_imgs = [draw_sheet(N, (0, N, 0, N), o, color, opt_cell, margin=1) for o in options]
    W = 4 * opt_imgs[0].width + 3 * 20 + 2 * PAD
    top = row_of(panels, GAP, labels=["fold"] * (len(panels) - 1), total_w=W)
    f_big, f_lbl = font(22), font(18)
    cap_h, lbl_h = 40, 30
    H = PAD + top.height + cap_h + 2 + PAD + lbl_h + opt_imgs[0].height + PAD
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    img.paste(top, (0, PAD))
    cap = "folded, then punched.  Unfolded:"
    d.text(((W - d.textlength(cap, font=f_big)) / 2, PAD + top.height + 8), cap, fill=TEXT, font=f_big)
    y = PAD + top.height + cap_h
    d.line([(PAD, y), (W - PAD, y)], fill=(55, 55, 70), width=2)
    y += 2 + PAD
    bboxes, x = [], PAD
    for i, o in enumerate(opt_imgs):
        lab = f"({'abcd'[i]})"
        d.text((x + (o.width - d.textlength(lab, font=f_lbl)) / 2, y + 2), lab, fill=TEXT, font=f_lbl)
        img.paste(o, (x, y + lbl_h))
        bboxes.append([x, y + lbl_h, x + o.width - 1, y + lbl_h + o.height - 1])
        x += o.width + 20
    return img, bboxes


def render_strip(N, states):
    panels = [draw_sheet(N, region, holes, STRIP_PAPER, 24) for region, holes in states]
    row = row_of(panels, 70, labels=["unfold"] * (len(panels) - 1), pad=20)
    img = Image.new("RGB", (row.width, row.height + 40), BG)
    img.paste(row, (0, 20))
    return img


# ── records ─────────────────────────────────────────────────────────────────
PRE = ["The sheet was folded {n} and then punched. Unfolding it step by step in my mind,",
       "I see {n} followed by a punch through all layers. Picturing the sheet being unfolded,",
       "To find the answer I undo {n} mentally, one at a time,"]
POST = [" Each unfolding mirrors the holes across its fold line.",
        " Every fold line acts as a mirror for the holes when the sheet opens.",
        " Opening each fold copies the holes to the other side as a mirror image."]


def make_record(sample_id, N, seq, punched, correct_pos, rng, images_dir):
    regions, lines = simulate(N, seq)
    states = unfold_states(punched, regions, lines)
    correct = states[-1][1]
    opts = distractors(N, punched, regions, lines, correct, rng)
    opts.insert(correct_pos, correct)
    color_idx = rng.randrange(len(PALETTE))
    img, bboxes = render_question(N, seq, regions, lines, punched, opts, PALETTE[color_idx])
    strip = render_strip(N, states)
    name, sname = f"{sample_id:06d}.png", f"intermediate_{sample_id:06d}.png"
    img.save(os.path.join(images_dir, name)); strip.save(os.path.join(images_dir, sname))
    ans = "abcd"[correct_pos]
    n_txt = "once" if len(seq) == 1 else "twice"
    n_alt = "one fold" if len(seq) == 1 else "two folds"
    t = rng.randrange(len(PRE))
    pre = PRE[t].format(n=n_txt if t == 0 else n_alt)
    post = [""] * 4
    post[correct_pos] = POST[rng.randrange(len(POST))]
    folds_txt = "; ".join(f"{i + 1}) {DIRS[d]}" for i, d in enumerate(seq))
    question = ("A square sheet of paper is folded as shown, and holes are then punched through all layers.\n"
                f"The folds, in order: {folds_txt}.\n"
                "Which option shows the sheet after it is completely unfolded?\n"
                "Options:\n(a) Option a\n(b) Option b\n(c) Option c\n(d) Option d")
    key = "-".join(seq) + "|" + ";".join(f"{r},{c}" for r, c in sorted(punched))
    return {
        "sample_id": sample_id, "img_path": f"images/{name}", "question": question, "answer": ans, "bboxs": bboxes,
        "reasoning_traces": {"pre_visual_text_think": pre, "intermediate_img_path": f"images/{sname}",
                             "post_visual_text_think": post,
                             "text_think": f" So the unfolded sheet matches option ({ans}).", "answer": ans},
        "dataset": "paper_folding", "transform_type": "fold",
        "transform_description": f"{len(seq)} fold{'s' if len(seq) > 1 else ''}, {len(punched)} punch{'es' if len(punched) > 1 else ''}",
        "shape_A_name": "sheet", "shape_C_name": "-".join(seq), "shape_A_family": "sheet", "shape_C_family": "sheet",
        "intermediate_key": key, "paper_color": color_idx,
        "option_holes": {"abcd"[i]: sorted(map(list, o)) for i, o in enumerate(opts)},
    }


def all_configs(N):
    out = []
    for n in (1, 2):
        for seq in itertools.product("LRTB", repeat=n):
            sim = simulate(N, seq)
            if sim is None:
                continue
            cells = cells_of(sim[0][-1])
            for k in (1, 2):
                for punched in itertools.combinations(cells, k):
                    out.append((seq, punched))
    return out


def build(configs, n, start_id, rng, images_dir, tag):
    os.makedirs(images_dir, exist_ok=True)
    recs = []
    for i in range(n):
        seq, punched = configs[i % len(configs)]
        recs.append(make_record(start_id + i, N_GRID, seq, punched, i % 4, rng, images_dir))
        if (i + 1) % 1000 == 0:
            print(f"{tag}: {i + 1}/{n}", flush=True)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grid", type=int, default=6)
    ap.add_argument("--per_config", type=int, default=9, help="training questions per seen configuration")
    ap.add_argument("--n_eval", type=int, default=417)
    ap.add_argument("--n_held", type=int, default=500)
    ap.add_argument("--held_frac", type=float, default=0.15)
    args = ap.parse_args()
    N_GRID = args.grid
    rng = random.Random(args.seed)
    configs = all_configs(N_GRID)
    rng.shuffle(configs)
    n_held = int(round(len(configs) * args.held_frac))
    held, seen = configs[:n_held], configs[n_held:]
    print(f"configurations: {len(configs)} total, {len(seen)} seen, {len(held)} held out", flush=True)
    out = args.output_dir
    train = build(seen, len(seen) * args.per_config, 0, rng, os.path.join(out, "images"), "train")
    rng.shuffle(train)
    ev_cfg = seen[:]; rng.shuffle(ev_cfg)
    ev = build(ev_cfg, args.n_eval, len(train), rng, os.path.join(out, "images"), "eval")
    ho_cfg = held[:]; rng.shuffle(ho_cfg)
    ho = build(ho_cfg, args.n_held, 0, rng, os.path.join(out, "held_out", "images"), "held_out")
    json.dump(train, open(os.path.join(out, "train.json"), "w"))
    json.dump(ev, open(os.path.join(out, "eval.json"), "w"))
    json.dump(ho, open(os.path.join(out, "held_out", "held_out.json"), "w"))
    for nm, r in (("train", train), ("eval", ev), ("held_out", ho)):
        dist = {a: sum(x["answer"] == a for x in r) for a in "abcd"}
        print(f"{nm}: {len(r)} records, answers {dist}, distinct strips {len({x['intermediate_key'] for x in r})}", flush=True)
