from common import *
S0 = ("L4", 0, 1)
(rec, qim) = q("std", 1)   # Y5 with L4's colour in the swapped set
lab = tk.label(rec, '/tmp/gen/std'); sid = tk.strip_id(lab)
# ---- T1 overview
f, a = canvas(10, 7.3)
txt(a, 3, 69.8, "Stage 1: every question passes through the model twice", 16, w="bold", ha="left")
st = strip(*sid)
pw, ph = pic(a, st, 3, 53.5, h=11); txt(a, 3 + pw / 2, 51.7, "Strip: the correct rotation", 11, GREY)
box(a, 34, 55.5, 17, 7, "#EAF1FA", BL); txt(a, 42.5, 60, "Vision encoder", 12, w="bold"); txt(a, 42.5, 57.4, "frozen", 11, BL)
arr(a, (3 + pw + .6, 59), (33.6, 59)); arr(a, (51.4, 59), (56.6, 59))
e = slots(a, 57.4, 57.5, 3, .55, TEL, TE); txt(a, (57.4 + e) / 2, 62.6, "Oracle latents Z (8 vectors)", 12, TE, "bold")
def row(y, name, sub, fc, ec, own):
    box(a, 3, y, 94, 17.6, "#FAFAFB", "#E5E7EB", r=1.2, z=1)
    txt(a, 5, y + 15.2, name, 13, w="bold", ha="left"); txt(a, 5 + (13.2 if own else 12.6), y + 15.2, sub, 11, GREY, ha="left")
    yy = y + 5.6
    box(a, 5, yy, 20, 4.6, "#ECEFF3", "#C4CAD3"); txt(a, 15, yy + 2.3, "picture + question", 11)
    box(a, 26, yy, 7.2, 4.6, "#ECEFF3", "#C4CAD3"); txt(a, 29.6, yy + 2.3, "start", 11)
    e = slots(a, 34.6, yy + .8, 3, .85, fc, ec)
    if own:
        for i in range(7): arr(a, (34.6 + i * 3.85 + 2.2, yy + 4.0), (34.6 + (i + 1) * 3.85 + .8, yy + 4.0), ec, 1.3, -.7, ms=7)
        box(a, e + 1.3, yy, 28.5, 4.6, "white", "#D1D5DB", ls=(0, (4, 3))); txt(a, e + 15.6, yy + 2.3, "rest of the reply not needed", 10.5, GREY)
    else:
        box(a, e + 1.3, yy, 28.5, 4.6, "#ECEFF3", "#C4CAD3"); txt(a, e + 15.6, yy + 2.3, "“… matches option (b).”", 11)
    return e, yy
e1, y1 = row(31.6, "Read pass", "oracle latents are placed in the slots", TEL, TE, False)
arr(a, (72.5, 57.2), (50, y1 + 4.4), TE, 1.8, .12)
txt(a, 34.6, y1 - 2.2, "distance loss × 0.05", 11, TE, ha="left"); txt(a, e1 + 15.6, y1 - 2.2, "cross-entropy on the reply text", 11, ha="center")
e2, y2 = row(11.0, "Write pass", "the model fills the slots itself, one after the other", ORL, OR, True)
txt(a, 34.6, y2 - 2.2, "contrastive loss (all 3,468 strips)  +  distance loss × 1, then × 100", 11, OR, "bold", ha="left")
a.plot([86, 98.4, 98.4], [59, 59, y2 - 2.2], color=TE, lw=1.6, zorder=5); arr(a, (98.4, y2 - 2.2), (86.5, y2 - 2.2), TE, 1.6)
a.lines[-1].set_clip_on(False)
arr(a, (50, 10.6), (50, 7.8)); box(a, 20, 2.4, 60, 5.2, "#F3EFFA", PU); txt(a, 50, 5, "Add both gradients → update the language model every 32 questions", 11.5, w="bold")
save(f, "t1_overview")

# ---- T2 question + chain
f, a = canvas(10, 6.4)
txt(a, 3, 60.8, "One question and its 8 latent slots", 16, w="bold", ha="left")
w, h = pic(a, qim, 3, 14, w=36.5)
def tag(px, py, n, c): 
    X, Y = 3 + px / 616 * w, 14 + h - py / 666 * h; a.add_patch(Circle((X, Y), 1.45, fc=c, ec="white", lw=1.4, zorder=8)); txt(a, X, Y, n, 11, "white", "bold", z=9)
tag(24, 24, "1", BL); tag(158, 222, "2", OR); tag(24, 490, "3", TE)
for i, (n, s, c) in enumerate((("1", "Example: A is rotated to B", BL), ("2", "Query shape C", OR), ("3", "Options: the four orientations of C", TE))):
    a.add_patch(Circle((4.6, 9.8 - i * 3.6), 1.3, fc=c, ec="none")); txt(a, 4.6, 9.8 - i * 3.6, n, 10.5, "white", "bold"); txt(a, 7.2, 9.8 - i * 3.6, s, 11.5, ha="left")
x = 44
txt(a, x, 54.6, "Text prompt", 12.5, w="bold", ha="left"); box(a, x, 45.2, 53, 7, LG, "#E5E7EB"); txt(a, x + 1.8, 48.7, f"“… The transformation from (A) to (B) is:\n{rec['transform_description']}.”", 11.5, ha="left", linespacing=1.4)
txt(a, x, 41, "Reply", 12.5, w="bold", ha="left")
box(a, x, 34, 14.2, 4.6, "#ECEFF3", "#C4CAD3"); txt(a, x + 7.1, 36.3, "short lead-in", 11); box(a, x + 15, 34, 6.4, 4.6, "white", INK); txt(a, x + 18.2, 36.3, "start", 11)
slots(a, x + 22.2, 34.9, 1.9, .35, ORL, OR); box(a, x + 40.6, 34, 4.8, 4.6, "white", INK); txt(a, x + 43, 36.3, "end", 11); box(a, x + 46.2, 34, 6.8, 4.6, "#ECEFF3", "#C4CAD3"); txt(a, x + 49.6, 36.3, "(b)", 11)
a.plot([x + 22, 45], [34.6, 27.4], color=OR, lw=1, ls=(0, (3, 3))); a.plot([x + 40.2, 96.6], [34.6, 27.4], color=OR, lw=1, ls=(0, (3, 3)))
box(a, 44, 4.8, 53, 22.6, "#FFFAF6", "#F0C9AE", z=1)
txt(a, 46, 25, "Inside the slots: each output becomes the next input", 11.5, w="bold", ha="left")
xs = [48.5, 58.5, 68.5]; 
for i, X in enumerate(xs + [89]):
    k = ["1", "2", "3", "8"][i]; ins = ["start", "h₁", "h₂", "h₇"][i]
    box(a, X - 3.2, 14.6, 6.4, 3.6, "#F3EFFA", PU); txt(a, X, 16.4, "model", 10.5, PU)
    txt(a, X, 11.4, ins, 12, INK if i == 0 else OR, "bold"); arr(a, (X, 12.7), (X, 14.5), GREY, 1.3, ms=9); arr(a, (X, 18.3), (X, 20), GREY, 1.3, ms=9); txt(a, X, 21.4, "h" + "₁₂₃₈"[i], 12.5, OR, "bold")
    if i in (0, 1): arr(a, (X + 1.8, 21.2), (xs[i + 1] - 1.8, 11.4), OR, 1.6, 0, ms=10)
txt(a, 78.7, 16.4, "…", 18, GREY); txt(a, 46, 6.2, "Orange arrow: value passed on unchanged, gradient × 0.1", 10.5, GREY, ha="left", va="bottom")
save(f, "t2_slots")

# ---- T3 oracle bands
f, a = canvas(10, 6.3)
txt(a, 3, 60, "How a strip becomes 8 oracle latents", 16, w="bold", ha="left"); txt(a, 3, 56.4, "Each cell is one patch feature. Cells of the same colour are averaged into one latent.", 11.5, GREY, ha="left")
cm = ["#4C78C8", "#F28E2B", "#59A14F", "#E15759", "#76B7B2", "#EDC948", "#B07AA1", "#9C755F"]
for (im, rows, cols, X, t) in ((strip("L4", 0, 1), 12, 22, 3, "90° strip: 12 × 22 = 264 patches, 33 per latent"), (strip("L4", 0, 2), 10, 28, 51.5, "180° strip: 10 × 28 = 280 patches, 35 per latent")):
    W = 45.5; w, h = pic(a, im, X, 27.5, w=W) if rows == 12 else pic(a, im, X, 27.5, w=W); m = rows * cols // 8; cw, ch = w / cols, h / rows
    for i in range(rows * cols):
        r, c = divmod(i, cols); a.add_patch(Rectangle((X + c * cw, 27.5 + h - (r + 1) * ch), cw, ch, fc=cm[min(i // m, 7)], ec="white", lw=.35, alpha=.42, zorder=5))
    txt(a, X + W / 2, 24.6 , t, 11.5, w="bold")
    s, g = 3.6, .9; x0 = X + (W - 8 * s - 7 * g) / 2
    for i in range(8): a.add_patch(Rectangle((x0 + i * (s + g), 14.5), s, s, fc=cm[i], ec="white", zorder=4)); txt(a, x0 + i * (s + g) + s / 2, 12.6, "z" + "₁₂₃₄₅₆₇₈"[i], 11.5)
    arr(a, (X + W / 2, 23), (X + W / 2, 19)); txt(a, X + W / 2 + 1.5, 21, "average", 10.5, GREY, ha="left")
txt(a, 3, 6.4, "Every band runs across the whole strip, so the shape before and after the rotation end up in the same latent.", 12, w="bold", ha="left")
txt(a, 3, 3.0, "z₁ covers the top of the strip and z₈ the bottom.", 11, GREY, ha="left"); save(f, "t3_bands")

# ---- T4 dictionary
f, a = canvas(10, 6.6)
txt(a, 3, 63, "The dictionary: every strip in every colour", 16, w="bold", ha="left")
txt(a, 3, 58.8, "One shape, one colour: 4 starts × 3 rotations = 12 strips", 12, w="bold", ha="left")
for c, t in enumerate(("90°", "180°", "270°")): txt(a, 16.5 + c * 15.4, 55.6, t, 11.5, GREY)
for r in range(4):
    txt(a, 8.0, 49.8 - r * 9.8, f"start {r + 1}", 11, GREY, ha="right")
    for c in range(3):
        im = strip("L4", r, c + 1, "T4"); W = 14.3; bg = Image.new("RGB", (660, 296), (18, 18, 22)); bg.paste(im, ((660 - im.width) // 2, (296 - im.height) // 2)); pic(a, bg, 9.3 + c * 15.4, 46.6 - r * 9.8, w=W)
txt(a, 60, 58.8, "The same strip in all 17 colours", 12, w="bold", ha="left")
names = [s["name"] for s in tk.SHAPES]
for i, n in enumerate(names):
    r, c = divmod(i, 4); im = strip("L4", 0, 1, n).crop((40, 70, 400, 200)); pic(a, im, 60 + c * 9.4, 52.6 - r * 4.55, w=8.7)
txt(a, 60, 27.6, "Multiply out", 12, w="bold", ha="left")
for i, (n, s) in enumerate((("17", "shapes"), ("4", "starts"), ("3", "rotations"), ("17", "colours"))):
    X = 63 + i * 10; txt(a, X, 23, n, 18, BL, "bold"); txt(a, X, 19.8, s, 10.5, GREY); 
    if i < 3: txt(a, X + 5, 23, "×", 14, GREY)
txt(a, 60, 14.6, "= 3,468 strips", 18, TE, "bold", ha="left")
txt(a, 3, 8.2, "The report's dictionary had 4,000 entries but only 204 different strips, with one colour per shape.", 11.5, ha="left")
txt(a, 3, 4.6, "There, colour alone narrowed the choice to one shape. Here it leaves all 17 shapes open.", 11.5, ha="left"); save(f, "t4_dictionary")

# ---- T5 centring, to scale
f, a = canvas(10, 4.7)
txt(a, 3, 44, "Why we subtract the average first", 16, w="bold", ha="left")
O = np.array([14, 7.0]); k = 29 / 60.5; M = O + [0, 60.5 * k]; sp = 19.5 * k
arr(a, O, M, GREY, 3, ms=16); txt(a, 21.5, 19, "shared part μ,\nlength 60.5", 11.5, GREY, ha="left"); arr(a, (21, 19), (14.5, 19), GREY, 1, ms=8)
for sx, c, n in ((-1, BL, "question 1"), (1, OR, "question 2")):
    P = M + [sx * sp, 0]; arr(a, M, P, c, 3, ms=14); arr(a, O, P, c, 1.4, ls=(0, (5, 3)), ms=11)
txt(a, 24.6, 36, "question-specific\nparts, length 19.5", 11.5, ha="left")
txt(a, 14, 4, "Schematic: lengths are to scale", 10.5, GREY)
box(a, 48, 23.2, 49, 14.6, LG, "#E5E7EB"); txt(a, 50, 34.6, "Before subtracting μ", 12.5, w="bold", ha="left"); txt(a, 50, 30.6, "Two different questions look almost the same:", 11.5, ha="left"); txt(a, 50, 26.6, "average cosine similarity 0.90", 13, RED, "bold", ha="left")
box(a, 48, 5.2, 49, 14.6, "#EFF7F5", "#BFE0DB"); txt(a, 50, 16.6, "After subtracting μ", 12.5, w="bold", ha="left"); txt(a, 50, 12.6, "Only colour, shape, start and rotation are left:", 11.5, ha="left"); txt(a, 50, 8.6, "strips of different shapes average about 0", 13, TE, "bold", ha="left"); save(f, "t5_centring")

# ---- T6 angles, to scale
f, a = canvas(10, 5.5)
txt(a, 3, 52, "Who pushes the latents, and where perfect latents end up", 16, w="bold", ha="left"); txt(a, 3, 48.6, "Angles are to scale: the angle between two centred latent blocks is arccos of their cosine similarity.", 11, GREY, ha="left")
def fan(ox, title, rays, R=30):
    txt(a, ox, 43.6, title, 12.5, w="bold", ha="left"); O = np.array([ox + 1, 6.0]); a.add_patch(Arc(O, 2 * R, 2 * R, theta1=0, theta2=92, color="#E5E7EB", lw=1.4))
    for ang, lab, c, lw, dy in rays:
        t = np.radians(ang); P = O + R * np.array([np.cos(t), np.sin(t)]); arr(a, O, P, c, lw, ms=13); txt(a, P[0] + 1.0, P[1] + dy, lab, 11, c, "bold" if c in (TE, OR) else "normal", ha="left", linespacing=1.25)
ac = lambda v: np.degrees(np.arccos(v))
fan(3, "Rivals of the correct strip", ((0, "correct strip", TE, 3, 0), (ac(.888), "near-twin, 27°", OR, 2.6, .4), (ac(.598), "same strip, other colour, 53°", GREY, 1.5, .8), (ac(.415), "same shape, turned, from 65°", GREY, 1.5, 1.4), (ac(-.026), "other shapes, about 90°", GREY, 1.5, 1.6)))
fan(53, "Perfect latents after the loss moved them", ((0, "oracle", TE, 3, -1.0), (ac(.993), "distance × 100: 7°", BL, 2.4, .5), (ac(.958), "temperature 0.2: 17°", GREY, 1.5, .6), (ac(.844), "each strip once: 32°", GREY, 1.5, -.2), (ac(.815), "report's loss: 35°", OR, 2.6, 1.9)))
txt(a, 3, 2.4, "Measured on the 204 strips in their original colours.", 10.5, GREY, ha="left"); save(f, "t6_angles")

# ---- T7 logged curves
C = {"nce_color": ([0, 50, 100, 150, 156], dict(retr=[.005, .115, .545, .6, .61], cos=[-.004, .193, .339, .368, .368], size=[1.79, 3.55, 3.17, 2.86, 2.86], own=[.27, .24, .23, .245, .235], ora=[.755, .66, .72, .705, .705])),
     "nce_land": ([0, 50, 100, 150, 156], dict(retr=[.61, .445, .635, .69, .675], cos=[.368, .292, .372, .392, .392], size=[2.86, 1.2, 1.01, 1, 1], own=[.235, .27, .305, .295, .29], ora=[.705, .68, .66, .685, .68])),
     "nce_long": (list(range(0, 683, 62)) + [743], dict(retr=[.675, .67, .805, .86, .845, .935, .975, .98, .97, .99, .99, .99, .99], cos=[.392, .419, .478, .506, .527, .565, .585, .604, .619, .627, .634, .636, .636],
                  size=[1, 1.03, .99, .97, .96, .97, 1, .99, .99, .99, .99, .99, .99], own=[.29, .32, .29, .32, .325, .325, .375, .43, .435, .45, .465, .495, .48], ora=[.68, .69, .675, .66, .665, .69, .66, .685, .695, .68, .715, .73, .72]))}
off = {"nce_color": 0, "nce_land": 156, "nce_long": 312}; bgc = {"nce_color": "#FBF3EC", "nce_land": "#EFF7F5", "nce_long": "#F6F7F9"}
f, axs = plt.subplots(2, 2, figsize=(10, 7)); f.subplots_adjust(left=.065, right=.965, top=.815, bottom=.085, hspace=.52, wspace=.17)
for ax, t, s, ks, ref in ((axs[0, 0], "Retrieval", "nearest of 200 oracle blocks is its own", (("retr", BL, ""),), None), (axs[0, 1], "Direction", "centred cosine to the oracle (1 = perfect)", (("cos", PU, ""),), None),
                     (axs[1, 0], "Size", "question-specific part, against the oracle", (("size", OR, ""),), 1), (axs[1, 1], "Accuracy", "from its own latents and from oracle latents", (("ora", TE, "oracle"), ("own", OR, "own")), 1 / 3)):
    for r, (u, d) in C.items():
        ax.axvspan(off[r], off[r] + u[-1], color=bgc[r], zorder=0)
        for k_, c, _ in ks: ax.plot([off[r] + v for v in u], d[k_], color=c, lw=2.2, marker="o", ms=4.8, mec="white", mew=.8, zorder=4)
    if ref: ax.axhline(ref, color=RED if ref < 1 else GREY, lw=1.1, ls=(0, (3, 3)), zorder=2)
    ax.set_xlim(0, 1055); ax.set_ylim(*((0, 4) if t == "Size" else (-.03, 1.02))); ax.set_xticks([0, 156, 312, 684, 1055]); ax.grid(axis="y", color="#E9EBEF", lw=.7); ax.set_axisbelow(True)
    ax.text(0, 1.155, t, transform=ax.transAxes, fontsize=13, fontweight="bold", color=INK); ax.text(0, 1.055, s, transform=ax.transAxes, fontsize=11, color=GREY)
axs[1, 0].set_xlabel("update"); axs[1, 1].set_xlabel("update"); axs[1, 1].text(1040, .80, "oracle", color=TE, ha="right", fontweight="bold"); axs[1, 1].text(1040, .54, "own", color=OR, ha="right", fontweight="bold"); axs[1, 1].text(330, .355, "", color=RED); axs[1, 1].text(1040, .30, "floor 33%", color=RED, ha="right", va="top", fontsize=10.5); axs[1, 0].text(1040, 1.1, "oracle size", color=GREY, ha="right", fontsize=10.5)
f.text(.03, .955, "What changed during the three runs", fontsize=16, fontweight="bold", color=INK)
for i, (r, s) in enumerate((("nce_color", "nce_color: distance weight 1"), ("nce_land", "nce_land: weight 100"), ("nce_long", "nce_long: weight 100, all questions"))):
    X = .03 + [0, .29, .53][i]; f.patches.append(Rectangle((X, .905), .018, .022, transform=f.transFigure, fc=bgc[r], ec="#C4CAD3", lw=.8)); f.text(X + .025, .908, s, fontsize=11, color=GREY)
save(f, "t7_curves")

# ---- T8 next stage
f, a = canvas(10, 4.9)
txt(a, 3, 45.6, "Answer stage: the label is what the latents show", 16, w="bold", ha="left")
R8, im8 = q("std", 1); l8 = tk.label(R8, '/tmp/gen/std'); alt = l8["step"] % 3 + 1; end = (l8["start"] + alt) % 4; shown = l8["letter"][end]; true = l8["letter"][l8["end"]]
txt(a, 11.5, 39.6, "1. Written latents", 12, w="bold"); slots(a, 4.4, 30, 1.6, .25, ORL, OR); txt(a, 11.5, 26.6, "from the model", 11, GREY)
arr(a, (19.6, 30.8), (25.4, 30.8)); txt(a, 38, 39.6, "2. Nearest strip", 12, w="bold"); W, H = pic(a, strip(l8["shape"], l8["start"], alt), 26.4, 24.2, w=23.2 if alt != 2 else 25); txt(a, 38, 21.6, f"shows a {alt * 90}° rotation", 11, GREY)
arr(a, (52.4, 30.8), (58, 30.8)); txt(a, 78, 39.6, "3. Option with that final orientation", 12, w="bold")
for i, b in enumerate(R8["bboxs"]):
    X = 59 + i * 9.7; pic(a, im8.crop([int(v) for v in b]), X, 26.6, w=8.8); txt(a, X + 4.4, 24.6, f"({'abcd'[i]})", 11.5, OR if i == shown else INK, "bold" if i == shown else "normal")
    if i == shown: a.add_patch(Rectangle((X - .3, 26.3), 9.4, 9.4, fc="none", ec=OR, lw=2.6, zorder=8))
    if i == true: a.add_patch(Rectangle((X - .3, 26.3), 9.4, 9.4, fc="none", ec=TE, lw=2.2, ls=(0, (3, 2)), zorder=8))
box(a, 3, 3.4, 94, 13.4, LG, "#E5E7EB")
txt(a, 5, 13.2, f"In this example the text says {l8['step'] * 90}°, but the latents show {alt * 90}°.", 12, w="bold", ha="left")
txt(a, 5, 9.6, f"Training label: option ({'abcd'[shown]}), orange, because that is what the latents show.", 11.5, OR, ha="left"); txt(a, 5, 6.2, f"True answer: option ({'abcd'[true]}), dashed. It is used for scoring, never as the label here.", 11.5, TE, ha="left"); save(f, "t8_next")
