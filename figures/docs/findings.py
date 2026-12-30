from common import *
# ---- F1: four facts
f, a = canvas(10, 5.0)
txt(a, 3, 47.2, "A strip is fixed by four facts", 16, w="bold", ha="left")
txt(a, 3, 43.6, "Colour-swapped test. Each bar shows how often the nearest strip has that fact right.", 11.5, GREY, ha="left")
w, h = pic(a, strip("L4", 0, 1, "T4"), 3, 20, w=29); txt(a, 17.5, 17.4, "Example strip", 11, GREY)
rows = [("Colour", "seen in the picture", 81.5, 91.1, 5.9), ("Shape", "seen in the picture", 11.5, 93.2, 5.9),
        ("Starting orientation", "seen in the picture", 40.7, 91.8, 25), ("Rotation", "stated in the text", 100, 100, 33.3)]
x0, W = 58, 34
for i, (n, src, r, new, ch) in enumerate(rows):
    y = 35.5 - i * 9.3
    txt(a, 37, y + 1.1, n, 12.5, w="bold", ha="left"); txt(a, 37, y - 1.6, src, 10.5, PU if "text" in src else BL, ha="left")
    for k, (v, c) in enumerate(((r, "#B6BCC6"), (new, TE))):
        yy = y + 0.35 - k * 3.1
        a.add_patch(Rectangle((x0, yy), W * v / 100, 2.6, fc=c, ec="none", zorder=3)); txt(a, x0 + W * v / 100 + 0.8, yy + 1.3, f"{v:g}%", 11, INK, ha="left")
    a.plot([x0 + W * ch / 100] * 2, [y - 3.2, y + 3.4], color=RED, lw=1.5, ls=(0, (3, 2)), zorder=5)
for x, c, s in ((37, "#B6BCC6", "Report run"), (52, TE, "New run")):
    a.add_patch(Rectangle((x, 1.2), 2, 2, fc=c)); txt(a, x + 2.9, 2.2, s, 11, ha="left")
a.plot([66, 68.4], [2.2, 2.2], color=RED, lw=1.5, ls=(0, (3, 2))); txt(a, 69.2, 2.2, "guessing", 11, ha="left")
txt(a, 3, 9.0, "Shape is scored when the colour is right;\norientation and rotation when the shape\nis right.", 10.5, GREY, ha="left", va="center", linespacing=1.4)
save(f, "f1_facts")

# ---- F2: colour swap
f, a = canvas(10, 5.2)
txt(a, 3, 49.2, "Same question, swapped colour: the report run follows the colour", 16, w="bold", ha="left")
(_, q0), (_, q1) = q("std", 0), q("swap", 0); crop = lambda im: im.crop((0, 0, 616, 666))
pic(a, crop(q0), 3, 11, w=26); pic(a, crop(q1), 32, 11, w=26)
txt(a, 16, 42.4, "Original question", 12, w="bold"); txt(a, 45, 42.4, "Colour-swapped question", 12, w="bold")
txt(a, 16, 7.6, "T4 is always purple", 10.5, GREY); txt(a, 45, 7.6, "Same T4, another shape's colour", 10.5, GREY)
txt(a, 63, 42.4, "What the nearest strip shows", 12, w="bold", ha="left")
for i, (n, v, c) in enumerate((("The colour's usual shape", 80.8, OR), ("The correct shape", 2.6, TE), ("Another shape", 16.6, "#B6BCC6"))):
    y = 33.5 - i * 9.3; txt(a, 63, y + 3.7, n, 11.5, ha="left"); a.add_patch(Rectangle((63, y - 1), 27 * v / 100 * 1.0, 3.2, fc=c)); txt(a, 63 + 27 * v / 100 + 0.8, y + 0.6, f"{v}%", 12, w="bold", ha="left")
txt(a, 63, 9.0, "417 questions, original dictionary", 10.5, GREY, ha="left")
save(f, "f2_colour")

# ---- F3 / F5: full tests over training
Q = np.array([5.0, 10.0, 15.95, 21.9, 27.85, 33.78])
S = dict(colour=[83.7, 86.6, 89.4, 92.1, 91.6, 91.1], shape=[37.0, 48.8, 70.2, 81.8, 90.8, 93.2], start=[42.1, 38.2, 52.5, 80.4, 91.3, 91.8], exact=[12.0, 15.6, 33.6, 60.2, 75.5, 77.5],
         own=[25.7, 31.4, 29.7, 40.3, 42.9, 46.0], snap=[37.6, 37.2, 40.8, 60.4, 59.7, 62.6], oracle=[71.9, 68.3, 62.4, 68.8, 62.6, 65.9])
def stages(ax, top):
    for x0, x1, n, c in ((0, 5, "nce_color", "#FBF3EC"), (5, 10, "nce_land", "#EFF7F5"), (10, 34.5, "nce_long", "#F6F7F9")):
        ax.axvspan(x0, x1, color=c, zorder=0); ax.text((x0 + x1) / 2, top, n, ha="center", va="bottom", fontsize=10, color=GREY)
def curves(name, title, sub, series, floor, ends):
    f, ax = plt.subplots(figsize=(10, 5)); f.subplots_adjust(left=.075, right=.80, top=.79, bottom=.13)
    stages(ax, 101)
    for k, lab, c, mk in series:
        ax.plot(Q, S[k], color=c, lw=2.4, marker=mk, ms=7, mec="white", mew=1, zorder=4)
        ax.text(34.9, S[k][-1] + ends.get(k, 0), f"{lab}  {S[k][-1]:g}%", color=c, va="center", fontsize=11.5, fontweight="bold", clip_on=False)
    for v, s in floor:
        ax.axhline(v, color=RED, lw=1.2, ls=(0, (3, 3)), zorder=2); ax.text(34, v + (-2 if v > 30 else 1.2), s, color=RED, fontsize=10.5, ha="right", va="top" if v > 30 else "bottom")
    ax.set_xlim(0, 34.5); ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 20)); ax.set_yticklabels([f"{t}%" for t in range(0, 101, 20)]); ax.set_xlabel("Questions seen since the released model (thousands)")
    ax.grid(axis="y", color="#E5E7EB", lw=.8); ax.set_axisbelow(True)
    f.text(.03, .945, title, fontsize=16, fontweight="bold", color=INK); f.text(.03, .895, sub, fontsize=11.5, color=GREY); save(f, name)
curves("f3_content", "Shape came first, then starting orientation", "What the written latents hold. Colour-swapped test, 417 questions.",
       (("colour", "Colour", "#9AA3AF", "s"), ("shape", "Shape", BL, "o"), ("start", "Orientation", PU, "^"), ("exact", "Exact strip", TE, "D")),
       ((25, "orientation by guessing: 25%"), (5.9, "shape by guessing: 6%")), {"colour": -4.6, "shape": 4.8, "start": 0})
curves("f5_use", "Better latents raise accuracy, with and without the snap", "Accuracy by what is in the latent slots. Colour-swapped test, 417 questions.",
       (("oracle", "Oracle", TE, "s"), ("snap", "After snap", BL, "o"), ("own", "Own latents", OR, "D")),
       ((33.3, "floor: 33%"),), {"oracle": 2.4, "snap": -2.4})

# ---- F4: distance weight, quick checks
f, axs = plt.subplots(1, 3, figsize=(10, 4.1)); f.subplots_adjust(left=.06, right=.985, top=.70, bottom=.15, wspace=.28)
u = [0, 50, 100, 150, 156]; u2 = [156 + v for v in u]
for ax, t, s, y1, y2, ref, lab, yl in ((axs[0], "Size", "question-specific part, against the oracle", [1.79, 3.55, 3.17, 2.86, 2.86], [2.86, 1.2, 1.01, 1.0, 1.0], 1, "oracle", (0, 4)),
      (axs[1], "Direction", "centred cosine to the oracle", [-.004, .193, .339, .368, .368], [.368, .292, .372, .392, .392], None, "", (-.05, 1)),
      (axs[2], "Similarity", "between different questions", [.979, .531, .568, .592, .592], [.592, .94, .944, .943, .943], .904, "oracle latents", (0, 1.05))):
    ax.axvspan(156, 312, color="#EFF7F5", zorder=0); ax.plot(u, y1, color=OR, lw=2.4, marker="o", ms=6, mec="white"); ax.plot(u2, y2, color=TE, lw=2.4, marker="o", ms=6, mec="white")
    if ref: ax.axhline(ref, color=GREY, lw=1.1, ls=(0, (3, 3))); ax.text(4 if ref == 1 else 222, ref - (.32 if ref == 1 else .105), lab, fontsize=10, color=GREY)
    ax.set_ylim(*yl); ax.set_xlim(-6, 316); ax.set_xticks([0, 156, 312]); ax.set_xlabel("update", fontsize=11); ax.text(0, 1.145, t, transform=ax.transAxes, fontsize=13, fontweight="bold", color=INK); ax.text(0, 1.06, s, transform=ax.transAxes, fontsize=10.5, color=GREY)
axs[0].text(78, .2, "weight 1", color=OR, ha="center", fontsize=11, fontweight="bold"); axs[0].text(234, .2, "weight 100", color=TE, ha="center", fontsize=11, fontweight="bold")
f.text(.03, .925, "A 100× stronger distance term fixes the size, not the direction", fontsize=16, fontweight="bold", color=INK); save(f, "f4_distance")
