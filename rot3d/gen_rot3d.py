"""3-D mental rotation (Shepard-Metzler style block shapes) in the LanteRn-Tetris record format.

Each question shows shape A, the same shape after a rotation (B), a query shape C and four options;
the model must pick C after the same rotation.  The intermediate ("mental") image is a strip showing
C at every 90-degree step of the rotation.  Shapes are chiral polycubes with no rotational symmetry,
drawn in isometric projection.  Rotations are 90/180/270 degrees about the vertical or the horizontal axis.

Outputs, relative to --output_dir:
  train.json, eval.json, images/                 17 seen shapes, disjoint question configurations
  held_out/held_out.json, held_out/images/        5 shapes never used in training

Needs only Pillow.  Example:
  python gen_rot3d.py --output_dir /workspace/data/rot3d
"""
import argparse
import itertools
import json
import os
import random

from PIL import Image, ImageDraw, ImageFont

BG = (18, 18, 22)
TEXT = (210, 210, 220)
ACCENT = (140, 170, 200)
PALETTE = [(231, 111, 81), (244, 162, 97), (233, 196, 106), (42, 157, 143), (86, 180, 233), (155, 114, 203),
           (224, 122, 176), (144, 190, 109), (200, 80, 80), (80, 140, 220), (230, 150, 60), (120, 200, 180),
           (190, 130, 230), (240, 200, 80), (100, 180, 120), (220, 100, 150), (150, 150, 235), (90, 200, 220),
           (235, 130, 100), (170, 210, 90), (210, 160, 220), (130, 170, 200)]
AXIS_NAME = {"z": "vertical", "x": "horizontal"}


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
def norm(cubes):
    mx = min(c[0] for c in cubes); my = min(c[1] for c in cubes); mz = min(c[2] for c in cubes)
    return frozenset((x - mx, y - my, z - mz) for x, y, z in cubes)


def rot(cubes, axis, k=1):
    """k quarter turns: about z, clockwise seen from above; about x, top tipping toward the viewer's left face."""
    out = set(cubes)
    for _ in range(k % 4):
        out = {(y, -x, z) for x, y, z in out} if axis == "z" else {(x, -z, y) for x, y, z in out}
    return norm(out)


def all_rotations(cubes):
    seen, frontier = {norm(cubes)}, [norm(cubes)]
    while frontier:
        cur = frontier.pop()
        for axis in "zx":
            nxt = rot(cur, axis)
            if nxt not in seen:
                seen.add(nxt); frontier.append(nxt)
    return seen


def mirror(cubes):
    return norm({(-x, y, z) for x, y, z in cubes})


def make_shapes(rng, n):
    """Three- or four-segment block 'snakes' that are chiral and have 24 distinct orientations."""
    dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    shapes, canon = [], set()
    tries = 0
    while len(shapes) < n and tries < 20000:
        tries += 1
        nseg = rng.choice([3, 3, 4])
        pos, cubes, prev = (0, 0, 0), [(0, 0, 0)], None
        ok = True
        for _ in range(nseg):
            cand = [d for d in dirs if prev is None or (d != prev and d != tuple(-v for v in prev))]
            d = rng.choice(cand)
            for _ in range(rng.choice([1, 2, 2, 3])):
                pos = (pos[0] + d[0], pos[1] + d[1], pos[2] + d[2])
                if pos in cubes:
                    ok = False
                    break
                cubes.append(pos)
            if not ok:
                break
            prev = d
        if not ok or not (5 <= len(cubes) <= 8):
            continue
        s = norm(cubes)
        if max(max(c) for c in s) > 3:
            continue
        rots = all_rotations(s)
        if len(rots) != 24 or mirror(s) in rots:
            continue
        key = min(tuple(sorted(r)) for r in rots | all_rotations(mirror(s)))
        if key in canon:
            continue
        canon.add(key); shapes.append(s)
    assert len(shapes) == n, f"only found {len(shapes)} shapes"
    return shapes


def orientations(shape):
    """8 starting orientations: 4 turns about the vertical axis x 2 tips about the horizontal axis."""
    return [rot(rot(shape, "x", j), "z", i) for j in range(2) for i in range(4)]


# ── drawing ─────────────────────────────────────────────────────────────────
C30 = 0.8660254


def _proj(p, s):
    x, y, z = p
    return ((x - y) * C30 * s, (x + y) * 0.5 * s - z * s)


def draw_shape(cubes, color, s, size):
    img = Image.new("RGB", (size, size), BG)
    d = ImageDraw.Draw(img)
    pts = [_proj((x + dx, y + dy, z + dz), s) for x, y, z in cubes for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)]
    minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
    miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
    ox, oy = size / 2 - (minx + maxx) / 2, size / 2 - (miny + maxy) / 2
    P = lambda p: (ox + _proj(p, s)[0], oy + _proj(p, s)[1])
    top = tuple(min(255, int(v * 1.12 + 18)) for v in color)
    left = tuple(int(v * 0.62) for v in color)
    edge = (12, 12, 16)
    cs = set(cubes)
    for x, y, z in sorted(cubes, key=lambda c: (c[0] + c[1] + c[2], c[2])):
        if (x, y, z + 1) not in cs:
            d.polygon([P((x, y, z + 1)), P((x + 1, y, z + 1)), P((x + 1, y + 1, z + 1)), P((x, y + 1, z + 1))], fill=top, outline=edge)
        if (x + 1, y, z) not in cs:
            d.polygon([P((x + 1, y, z)), P((x + 1, y + 1, z)), P((x + 1, y + 1, z + 1)), P((x + 1, y, z + 1))], fill=color, outline=edge)
        if (x, y + 1, z) not in cs:
            d.polygon([P((x, y + 1, z)), P((x + 1, y + 1, z)), P((x + 1, y + 1, z + 1)), P((x, y + 1, z + 1))], fill=left, outline=edge)
    return img


def arrow(draw, p0, p1, fill, width=3, head=10):
    (x0, y0), (x1, y1) = p0, p1
    draw.line([p0, p1], fill=fill, width=width)
    length = max(1e-6, ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    draw.polygon([p1, (x1 - ux * head - uy * head * 0.6, y1 - uy * head + ux * head * 0.6),
                  (x1 - ux * head + uy * head * 0.6, y1 - uy * head - ux * head * 0.6)], fill=fill)


def render_question(A, B, C, options, colA, colC):
    PAN, OPT, PAD, W = 160, 128, 18, 616
    f_big, f_lbl = font(20), font(18)
    H = PAD + PAN + 10 + PAN + 14 + 30 + OPT + PAD
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    t1 = "is rotated to"
    tw = int(d.textlength(t1, font=f_big))
    x0 = (W - (2 * PAN + tw + 40)) // 2
    img.paste(draw_shape(A, colA, 20, PAN), (x0, PAD))
    d.text((x0 + PAN + 20, PAD + PAN // 2 - 12), t1, fill=TEXT, font=f_big)
    img.paste(draw_shape(B, colA, 20, PAN), (int(x0 + PAN + 40 + tw), PAD))
    y = PAD + PAN + 5
    d.line([(PAD, y), (W - PAD, y)], fill=(55, 55, 70), width=2)
    y += 5
    d.text((x0 - 10, y + PAN // 2 - 12), "As", fill=TEXT, font=f_big)
    img.paste(draw_shape(C, colC, 20, PAN), (x0 + 40, y))
    d.text((x0 + 40 + PAN + 20, y + PAN // 2 - 12), t1 + "  ?", fill=TEXT, font=f_big)
    y += PAN + 14
    bboxes, x = [], (W - (4 * OPT + 3 * 20)) // 2
    for i, o in enumerate(options):
        lab = f"({'abcd'[i]})"
        d.text((x + (OPT - d.textlength(lab, font=f_lbl)) / 2, y + 2), lab, fill=TEXT, font=f_lbl)
        img.paste(draw_shape(o, colC, 15, OPT), (x, y + 30))
        d.rectangle([x, y + 30, x + OPT - 1, y + 30 + OPT - 1], outline=(55, 55, 70))
        bboxes.append([x, y + 30, x + OPT - 1, y + 30 + OPT - 1])
        x += OPT + 20
    return img, bboxes


def render_strip(states, color, axis):
    PAN, GAP, PAD = 160, 70, 20
    W = len(states) * PAN + (len(states) - 1) * GAP + 2 * PAD
    img = Image.new("RGB", (W, PAN + 2 * PAD + 20), BG)
    d = ImageDraw.Draw(img)
    f = font(13)
    x = PAD
    for i, s in enumerate(states):
        img.paste(draw_shape(s, color, 20, PAN), (x, PAD + 20))
        x += PAN
        if i < len(states) - 1:
            yc = PAD + 20 + PAN // 2
            arrow(d, (x + 8, yc), (x + GAP - 8, yc), ACCENT)
            lab = "90° " + AXIS_NAME[axis][:4] + "."
            d.text((x + (GAP - d.textlength(lab, font=f)) / 2, yc - 26), lab, fill=TEXT, font=f)
            x += GAP
    return img


# ── records ─────────────────────────────────────────────────────────────────
PRE = ["The reference pair shows a {t} from source to target. Applying that same rotation to the query object in my mind,",
       "By examining the A→B pair, I identify a {t}. Applying this mentally to the query object,",
       "The source object was turned by a {t} to get the target. Doing the same to the query object mentally,"]


def describe(axis, k):
    return f"{90 * k}° rotation about the {AXIS_NAME[axis]} axis"


def make_record(sample_id, cfg, shapes, names, correct_pos, rng, images_dir):
    a, oa, c, oc, axis, k = cfg
    A = orientations(shapes[a])[oa]; B = rot(A, axis, k)
    C = orientations(shapes[c])[oc]
    states = [rot(C, axis, i) for i in range(k + 1)]
    correct = states[-1]
    other = "x" if axis == "z" else "z"
    same_axis = [(describe(axis, j) if j else "identity", rot(C, axis, j)) for j in range(4) if j != k]
    extra = [("mirror image of the answer", mirror(correct)), (describe(other, k), rot(C, other, k))]
    rng.shuffle(same_axis); rng.shuffle(extra)
    picks = same_axis[:2] + extra[:1]
    assert len({correct} | {p[1] for p in picks}) == 4
    rng.shuffle(picks)
    t = describe(axis, k)
    opts = picks[:]
    opts.insert(correct_pos, (t, correct))
    img, bboxes = render_question(A, B, C, [o[1] for o in opts], PALETTE[a % len(PALETTE)], PALETTE[c % len(PALETTE)])
    strip = render_strip(states, PALETTE[c % len(PALETTE)], axis)
    name, sname = f"{sample_id:06d}.png", f"intermediate_{sample_id:06d}.png"
    img.save(os.path.join(images_dir, name)); strip.save(os.path.join(images_dir, sname))
    ans = "abcd"[correct_pos]
    post = [""] * 4
    post[correct_pos] = f" This option shows the query object after the same {t} seen in the example."
    question = ("Image (A) is to image (B) as image (C) is to which of the following options?\n"
                f"The transformation from (A) to (B) is: {t}.\n"
                "Options:\n(a) Option a\n(b) Option b\n(c) Option c\n(d) Option d")
    return {
        "sample_id": sample_id, "img_path": f"images/{name}", "question": question, "answer": ans, "bboxs": bboxes,
        "reasoning_traces": {"pre_visual_text_think": PRE[rng.randrange(len(PRE))].format(t=t),
                             "intermediate_img_path": f"images/{sname}", "post_visual_text_think": post,
                             "text_think": f" So the answer is option ({ans}).", "answer": ans},
        "dataset": "rot3d_analogy", "transform_type": "rotation3d", "transform_description": t,
        "shape_A_name": names[a], "shape_C_name": names[c], "shape_A_family": "polycube", "shape_C_family": "polycube",
        "option_transforms": {"abcd"[i]: o[0] for i, o in enumerate(opts)},
        "intermediate_key": f"{names[c]}_{oc}_{axis}{k}",
    }


def build(cfgs, start_id, shapes, names, rng, images_dir, tag):
    os.makedirs(images_dir, exist_ok=True)
    recs = []
    for i, cfg in enumerate(cfgs):
        recs.append(make_record(start_id + i, cfg, shapes, names, i % 4, rng, images_dir))
        if (i + 1) % 1000 == 0:
            print(f"{tag}: {i + 1}/{len(cfgs)}", flush=True)
    return recs


def configs(shape_ids):
    return [(a, oa, c, oc, axis, k) for a in shape_ids for c in shape_ids if a != c
            for oa in range(8) for oc in range(8) for axis in "zx" for k in (1, 2, 3)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_train", type=int, default=7935)
    ap.add_argument("--n_eval", type=int, default=417)
    ap.add_argument("--n_held", type=int, default=500)
    ap.add_argument("--n_seen_shapes", type=int, default=17)
    ap.add_argument("--n_held_shapes", type=int, default=5)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    n = args.n_seen_shapes + args.n_held_shapes
    shapes = make_shapes(rng, n)
    names = [f"S{i:02d}" for i in range(n)]
    seen, held = list(range(args.n_seen_shapes)), list(range(args.n_seen_shapes, n))
    cfg_seen = configs(seen); rng.shuffle(cfg_seen)
    cfg_held = configs(held); rng.shuffle(cfg_held)
    out = args.output_dir
    train = build(cfg_seen[:args.n_train], 0, shapes, names, rng, os.path.join(out, "images"), "train")
    ev = build(cfg_seen[args.n_train:args.n_train + args.n_eval], args.n_train, shapes, names, rng, os.path.join(out, "images"), "eval")
    ho = build(cfg_held[:args.n_held], 0, shapes, names, rng, os.path.join(out, "held_out", "images"), "held_out")
    json.dump(train, open(os.path.join(out, "train.json"), "w"))
    json.dump(ev, open(os.path.join(out, "eval.json"), "w"))
    json.dump(ho, open(os.path.join(out, "held_out", "held_out.json"), "w"))
    json.dump({names[i]: sorted(map(list, shapes[i])) for i in range(n)}, open(os.path.join(out, "shapes.json"), "w"))
    tk = {r["intermediate_key"] for r in train}
    for nm, r in (("train", train), ("eval", ev), ("held_out", ho)):
        dist = {a: sum(x["answer"] == a for x in r) for a in "abcd"}
        keys = {x["intermediate_key"] for x in r}
        print(f"{nm}: {len(r)} records, answers {dist}, distinct strips {len(keys)}, strips also in train {len(keys & tk)}", flush=True)
