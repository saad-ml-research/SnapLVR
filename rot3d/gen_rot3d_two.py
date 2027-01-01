"""Harder 3-D mental rotation: two rotations in a row, about different axes.  Same record format as gen_rot3d.py.

What is different from gen_rot3d.py
  two rotations     e.g. 90 degrees about the vertical axis, then 180 degrees about the horizontal axis
  random colours    colour says nothing about the shape
  nothing hidden    every block of the query shape is visible in the starting view, so the answer can be worked out
  fair options      the three wrong options are the same shape after other pairs of rotations, so no option stands out
  new strips        no (shape, start, rotations) of the test questions occurs in training

The camera never moves (isometric view). The strip has three pictures: start, after the first and after the second rotation.
  python gen_rot3d_two.py --output_dir /workspace/data/rot3d_two
"""
import argparse, itertools, json, os, random
from PIL import Image, ImageDraw
import gen_rot3d as g

COLORS = [(231, 111, 81), (233, 196, 106), (42, 157, 143), (86, 180, 233), (155, 114, 203), (224, 122, 176),
          (144, 190, 109), (200, 80, 80), (80, 120, 220), (230, 150, 60), (190, 190, 200)]
PAIRS = [(a, i, b, j) for a, b in ("zx", "xz") for i in (1, 2, 3) for j in (1, 2, 3)]
WORDS = {"z": "about the vertical axis", "x": "about the horizontal axis"}


def turn(s, p):
    return g.rot(g.rot(s, p[0], p[1]), p[2], p[3])


def visible(cubes, s=12, size=150):
    """True if every block shows a clear part of at least one face. Same drawing order as draw_shape, one colour per block."""
    img = Image.new("RGB", (size, size)); d = ImageDraw.Draw(img); cs = set(cubes)
    P = lambda p: (size / 2 + g._proj(p, s)[0], size / 2 - 10 + g._proj(p, s)[1])
    order = sorted(cubes, key=lambda c: (c[0] + c[1] + c[2], c[2]))
    for n, (x, y, z) in enumerate(order):
        c = (20 * (n + 1), 0, 0)
        if (x, y, z + 1) not in cs: d.polygon([P((x, y, z + 1)), P((x + 1, y, z + 1)), P((x + 1, y + 1, z + 1)), P((x, y + 1, z + 1))], fill=c)
        if (x + 1, y, z) not in cs: d.polygon([P((x + 1, y, z)), P((x + 1, y + 1, z)), P((x + 1, y + 1, z + 1)), P((x + 1, y, z + 1))], fill=c)
        if (x, y + 1, z) not in cs: d.polygon([P((x, y + 1, z)), P((x + 1, y + 1, z)), P((x + 1, y + 1, z + 1)), P((x, y + 1, z + 1))], fill=c)
    seen = {c[0]: n for n, c in img.getcolors(100000)}
    return all(seen.get(20 * (n + 1), 0) > 0.4 * s * s for n in range(len(order)))


def connected(c):
    todo = [next(iter(c))]; seen = set(todo)
    while todo:
        x, y, z = todo.pop()
        for n in ((x + 1, y, z), (x - 1, y, z), (x, y + 1, z), (x, y - 1, z), (x, y, z + 1), (x, y, z - 1)):
            if n in c and n not in seen: seen.add(n); todo.append(n)
    return len(seen) == len(c)


def one_reading(cubes):
    """False if moving some blocks along the line of sight gives another solid with exactly the same picture."""
    look = lambda c: g.draw_shape(c, COLORS[0], 20, 160).tobytes()
    L, pic = sorted(cubes), look(cubes)
    for r in range(1, len(L)):
        for part in itertools.combinations(L, r):
            for k in (-2, -1, 1, 2):
                m = (set(L) - set(part)) | {(x + k, y + k, z + k) for x, y, z in part}
                if len(m) == len(L) and connected(m) and g.norm(m) != g.norm(L) and look(g.norm(m)) == pic:
                    return False
    return True


def strip_picture(states, color, p):
    PAN, GAP, PAD = 160, 78, 20
    W = 3 * PAN + 2 * GAP + 2 * PAD
    img = Image.new("RGB", (W, PAN + 2 * PAD + 20), g.BG); d = ImageDraw.Draw(img); f = g.font(13); x = PAD
    for i, s in enumerate(states):
        img.paste(g.draw_shape(s, color, 20, PAN), (x, PAD + 20)); x += PAN
        if i < 2:
            yc = PAD + 20 + PAN // 2
            g.arrow(d, (x + 8, yc), (x + GAP - 8, yc), g.ACCENT)
            lab = f"{90 * p[2 * i + 1]}° {g.AXIS_NAME[p[2 * i]][:4]}."
            d.text((x + (GAP - d.textlength(lab, font=f)) / 2, yc - 26), lab, fill=g.TEXT, font=f); x += GAP
    return img


def record(i, shape_a, a0, name, c0, start, p, pos, rng, folder):
    answer = turn(c0, p); wrong, used = [], {answer}
    for q in rng.sample(PAIRS, len(PAIRS)):
        o = turn(c0, q)
        if o not in used:
            used.add(o); wrong.append((q, o))
        if len(wrong) == 3: break
    opts = wrong[:]; opts.insert(pos, (p, answer))
    looks = [g.draw_shape(o, COLORS[0], 15, 128).tobytes() for _, o in opts]
    if len(set(looks)) < 4:
        return None  # two options would look the same from this side
    ca, cc = rng.randrange(len(COLORS)), rng.randrange(len(COLORS))
    img, boxes = g.render_question(a0, turn(a0, p), c0, [o for _, o in opts], COLORS[ca], COLORS[cc])
    say = lambda q: f"{90 * q[1]}° rotation {WORDS[q[0]]}, then {90 * q[3]}° rotation {WORDS[q[2]]}"
    t, ans = say(p), "abcd"[pos]
    fn, sn = f"images/{i:06d}.png", f"images/intermediate_{i:06d}.png"
    img.save(os.path.join(folder, fn)); strip_picture([c0, g.rot(c0, p[0], p[1]), answer], COLORS[cc], p).save(os.path.join(folder, sn))
    post = [""] * 4; post[pos] = " This option shows the query object after the same two rotations."
    return {"sample_id": i, "img_path": fn, "answer": ans, "bboxs": boxes,
            "question": "Image (A) is to image (B) as image (C) is to which of the following options?\n"
                        f"The transformation from (A) to (B) is: {t}.\nOptions:\n(a) Option a\n(b) Option b\n(c) Option c\n(d) Option d",
            "reasoning_traces": {"pre_visual_text_think": f"The source object was turned by a {t}. Doing the same to the query object mentally,",
                                 "intermediate_img_path": sn, "post_visual_text_think": post,
                                 "text_think": f" So the answer is option ({ans}).", "answer": ans},
            "dataset": "rot3d_two", "transform_type": "rotation3d_two", "transform_description": t, "shape_A_name": shape_a, "shape_C_name": name,
            "start": start, "pair": list(p), "color": cc, "option_pairs": {"abcd"[k]: list(q) for k, (q, _) in enumerate(opts)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", required=True); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n_train", type=int, default=7935); ap.add_argument("--n_eval", type=int, default=417); ap.add_argument("--n_held", type=int, default=500)
    a = ap.parse_args(); rng = random.Random(a.seed)
    shapes = []
    for s in g.make_shapes(random.Random(a.seed), 45):
        if len(shapes) == 22: break
        starts = [o for o in sorted(g.all_rotations(s), key=sorted) if visible(o) and one_reading(o)]
        if len(starts) >= 8 and len(shapes) < 22:
            shapes.append((f"S{len(shapes):02d}", rng.sample(starts, 8)))
    assert len(shapes) == 22, len(shapes)
    seen, new = shapes[:17], shapes[17:]
    keys = [(n, k, p) for n, st in seen for k in range(8) for p in PAIRS]; rng.shuffle(keys)
    cut = int(0.15 * len(keys))
    splits = (("", "train.json", a.n_train, seen, keys[cut:]), ("", "eval.json", a.n_eval, seen, keys[:cut]),
              ("held_out", "held_out.json", a.n_held, new, [(n, k, p) for n, st in new for k in range(8) for p in PAIRS]))
    i = 0
    for sub, fname, n, group, pool in splits:
        folder = os.path.join(a.output_dir, sub); os.makedirs(os.path.join(folder, "images"), exist_ok=True)
        look, recs, order = dict(group), [], []
        while len(recs) < n:
            if not order: order = rng.sample(pool, len(pool))
            name, k, p = order.pop(); an = rng.choice([m for m, _ in group if m != name])
            r = record(i, an, rng.choice(look[an]), name, look[name][k], k, p, len(recs) % 4, rng, folder)
            if r: recs.append(r); i += 1
        rng.shuffle(recs); json.dump(recs, open(os.path.join(folder, fname), "w"))
        ids = {(r["shape_C_name"], r["start"], *r["pair"]) for r in recs}
        if fname == "train.json": train_ids = ids
        print(f"{fname}: {len(recs)} questions, {len(ids)} different strips, {len(ids & train_ids)} of them in training", flush=True)


if __name__ == "__main__":
    main()
