"""Main method figure: stage 1 (contrastive supervision of predicted latents) and
stage 2 (snapping predicted latents to the nearest training oracle at inference).

  python figures/method_figure.py            # writes figures/method.pdf and figures/method.png

Needs five example questions and their intermediate images from the LanteRn-Tetris data in
figures/assets/ as q0.png..q4.png and s0.png..s4.png (question i and strip i must belong together).
They are not stored in this repository.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Polygon, PathPatch
from matplotlib.path import Path
from PIL import Image

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42})

BLUE, BLUE_E = "#A9CCEA", "#2F5D8A"        # text embeddings
GREEN, GREEN_E = "#B4DDAA", "#3B7A3B"      # image embeddings
ORANGE, ORANGE_E = "#F6B08C", "#C0562B"    # predicted latents
PALE, PALE_E = "#FBE3D6", "#C0562B"        # latent start / end
TEAL, TEAL_E = "#9ADBD0", "#1A6B7C"        # oracle / retrieved latents
BAR, BAR_E = "#DCDAF3", "#5B57A6"          # the model
INK, GREY = "#1E2433", "#8A90A0"
S = 2.5                                     # token size

GLYPHS = [[(0, 0), (1, 0), (2, 0), (2, 1)], [(0, 0), (1, 0), (1, 1), (2, 1)], [(0, 0), (1, 0), (2, 0), (1, 1)],
          [(0, 1), (0, 0), (1, 0), (1, 1)], [(0, 0), (0, 1), (1, 1), (2, 1)]]
GLYPH_C = ["#B06AD9", "#E7A12B", "#D9652F", "#3F8FD6", "#4FB06A"]


def tok(ax, x, y, fc, ec, label=None, dashed=False, alpha=1.0, lw=1.1, size=S, z=3):
    ax.add_patch(FancyBboxPatch((x - size / 2, y - size / 2), size, size, boxstyle="round,pad=0,rounding_size=0.45",
                                fc=fc, ec=ec, lw=lw, ls=(0, (2.2, 1.6)) if dashed else "-", alpha=alpha, zorder=z))
    if label:
        ax.text(x, y, label, ha="center", va="center", fontsize=7.5, color=INK, zorder=z + 1, alpha=alpha)


def arrow(ax, p0, p1, color=INK, lw=1.2, rad=0.0, ls="-", head=7, z=4, alpha=1.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_length={head / 10},head_width={head / 22}",
                                 mutation_scale=10, color=color, lw=lw, ls=ls, alpha=alpha,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def glyph(ax, x, y, i, u=0.62):
    for cx, cy in GLYPHS[i % len(GLYPHS)]:
        ax.add_patch(Rectangle((x + (cx - 1.5) * u, y + (cy - 1) * u), u, u, fc=GLYPH_C[i % len(GLYPH_C)], ec="white", lw=0.4, zorder=5))


def ice(ax, x, y, s=1.1, z=9):
    """A small ice cube: marks a frozen module."""
    a, b = 0.866 * s, 0.5 * s
    e = "#3D86B8"
    ax.add_patch(Polygon([(x, y + s), (x + a, y + b), (x, y), (x - a, y + b)], closed=True, fc="#EAF6FE", ec=e, lw=0.9, zorder=z))
    ax.add_patch(Polygon([(x - a, y + b), (x, y), (x, y - s), (x - a, y - b)], closed=True, fc="#B5DCF4", ec=e, lw=0.9, zorder=z))
    ax.add_patch(Polygon([(x, y), (x + a, y + b), (x + a, y - b), (x, y - s)], closed=True, fc="#86C4EA", ec=e, lw=0.9, zorder=z))
    ax.plot([x - 0.62 * a, x - 0.62 * a], [y + 0.05 * s, y - 0.35 * s], color="white", lw=1.0, zorder=z + 1, solid_capstyle="round")


def fire(ax, x, y, s=1.2, z=9):
    """A small flame: marks a module that is trained."""
    def flame(k, dy, fc, ec, lw):
        pts = [(0.0, -1.0), (-0.95, -1.0), (-0.9, 0.05), (-0.15, 1.15), (-0.05, 0.45), (0.25, 0.3), (0.4, 0.62),
               (1.0, -0.1), (0.85, -1.0), (0.0, -1.0)]
        codes = [Path.MOVETO] + [Path.CURVE4] * 9
        v = [(x + px * s * k, y + dy * s + py * s * k) for px, py in pts]
        ax.add_patch(PathPatch(Path(v, codes), fc=fc, ec=ec, lw=lw, zorder=z, joinstyle="round"))
    flame(1.0, 0.0, "#F2672E", "#B5401B", 0.9)
    flame(0.52, -0.42, "#FFCB52", "none", 0)


def picture(ax, name, cx, cy, h):
    """Place an example image from figures/assets, centred at (cx, cy) with height h (data units)."""
    im = Image.open(os.path.join(ASSETS, name)).convert("RGB")
    w = h * im.width / im.height
    ax.imshow(im, extent=(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2), zorder=3, interpolation="lanczos", aspect="auto")
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc="none", ec="#3A3F4F", lw=0.6, zorder=4))


def brace(ax, x0, x1, y, text, dy=-1.7):
    ax.plot([x0, x0, x1, x1], [y + 0.5, y, y, y + 0.5], color=GREY, lw=0.9, zorder=2)
    ax.text((x0 + x1) / 2, y + dy, text, ha="center", va="center", fontsize=8.5, color=INK)


def model_row(ax, y0, retrieved=False, frozen=False):
    """Input tokens, the model bar and the predicted latents above it.  Returns x positions."""
    yin, ybar, yout = y0, y0 + 4.6, y0 + 13.2
    q = [5, 8, 11]; im = [16, 19, 22]; pre = [27.5, 30.5]
    ls, slots, le = 35, [38.5, 42, 45.5, 49], 52.5
    post = [57, 60]
    for x in q: tok(ax, x, yin, BLUE, BLUE_E)
    for x in im: tok(ax, x, yin, GREEN, GREEN_E)
    for x in pre: tok(ax, x, yin, BLUE, BLUE_E)
    tok(ax, ls, yin, PALE, PALE_E, r"$L_s$", dashed=True)
    for x in slots:
        tok(ax, x, yin, TEAL if retrieved else ORANGE, TEAL_E if retrieved else ORANGE_E, dashed=not retrieved)
    tok(ax, le, yin, PALE, PALE_E, r"$L_e$", dashed=True)
    for x in post: tok(ax, x, yin, BLUE, BLUE_E)
    brace(ax, q[0] - 1.4, q[-1] + 1.4, yin - 2.2, "Question")
    brace(ax, im[0] - 1.4, im[-1] + 1.4, yin - 2.2, "Image")
    brace(ax, slots[0] - 1.4, slots[-1] + 1.4, yin - 2.2, "Latent slots (8)")
    ax.add_patch(FancyBboxPatch((2.5, ybar), 60.5, 4.6, boxstyle="round,pad=0,rounding_size=1.2", fc=BAR, ec=BAR_E, lw=1.3, zorder=2))
    ax.text(16.0, ybar + 2.3, "Vision-Language Model", ha="center", va="center", fontsize=10, color=INK, zorder=6)
    (ice if frozen else fire)(ax, 27.6, ybar + 2.35, 1.25)
    outs = [ls] + slots[:-1]
    fade = 0.45 if retrieved else 1.0
    for i, x in enumerate(outs):
        tok(ax, x, yout, ORANGE, ORANGE_E, dashed=True, alpha=fade)
        arrow(ax, (x, ybar + 4.6), (x, yout - S / 2 - 0.1), color=ORANGE_E, lw=0.9, head=5, alpha=fade)
        # the output at one position becomes the input at the next (drawn in front of the bar)
        if not retrieved:
            arrow(ax, (x + 0.5, yout - S / 2), (slots[i] - 0.3, yin + S / 2 + 0.1), color=ORANGE_E, lw=0.8, head=5, z=7, alpha=0.9)
    return dict(yin=yin, ybar=ybar, yout=yout, slots=slots, outs=outs, post=post)


def build(path_base):
    fig, ax = plt.subplots(figsize=(11.0, 9.35))
    ax.set_xlim(0, 108); ax.set_ylim(-3, 92.4); ax.axis("off")

    # ───────────── Stage 1 ─────────────
    ax.text(1.5, 90.0, "Stage 1 (training): contrastive supervision of the latents the model writes",
            fontsize=12, fontweight="bold", color=INK, va="center")
    rows_y = [54.5, 50.3, 46.1]
    ch, cw, mx = 4.2, 7.4, 62.0
    SIM = [[0.91, 0.12, 0.08], [0.15, 0.88, 0.11], [0.07, 0.14, 0.93]]   # illustrative similarities
    my, top = rows_y[-1] - ch / 2, rows_y[0] + ch / 2
    # one example question -> model -> predicted latents; the other rows are other questions
    ax.text(17.55, 73.0, "Question", ha="center", va="center", fontsize=9, color=INK)
    ax.text(53.0, top + 1.6, "Written latents", ha="center", va="center", fontsize=9, color=ORANGE_E)
    for r, yy in enumerate(rows_y):
        if r == 0:
            picture(ax, "q0_full.png", 17.55, 56.0, h=31.0)
            arrow(ax, (34.3, yy), (37.6, yy), color=INK, lw=1.0, head=5)
            ax.add_patch(FancyBboxPatch((37.6, yy - 2.0), 8.2, 4.0, boxstyle="round,pad=0,rounding_size=1.1", fc=BAR, ec=BAR_E, lw=1.2, zorder=2))
            ax.text(40.6, yy, "VLM", ha="center", va="center", fontsize=10, color=INK, zorder=6)
            fire(ax, 44.2, yy + 0.05, 1.0)
            arrow(ax, (46.0, yy), (48.0, yy), color=ORANGE_E, lw=1.0, head=5)
        for k in range(4):
            tok(ax, 49.4 + k * 2.4, yy, ORANGE, ORANGE_E, dashed=True, size=1.9, lw=0.9, alpha=1.0 if r == 0 else 0.55)
        arrow(ax, (58.2, yy), (mx - 0.5, yy), color=ORANGE_E, lw=1.0, head=5, alpha=1.0 if r == 0 else 0.55)
        for col in range(4):
            w = cw if col < 3 else 3.4
            x0 = mx + col * cw
            pos = col == r
            ax.add_patch(Rectangle((x0, yy - ch / 2), w, ch, fc="#CDEBD0" if pos else "#F1F2F5", ec="white", lw=1.4, zorder=3))
            ax.text(x0 + w / 2, yy, f"{SIM[r][col]:.2f}" if col < 3 else "\u22ef", ha="center", va="center",
                    fontsize=8, color="#1B5E20" if pos else GREY, fontweight="bold" if pos else "normal", zorder=4)
    ax.text(41.3, (rows_y[1] + rows_y[2]) / 2, "other questions", ha="center", va="center", fontsize=8.5, color=GREY, style="italic")
    # one example rotation picture -> frozen vision encoder -> oracle latents; the other columns are other targets
    for col in range(3):
        xx = mx + col * cw + cw / 2
        if col == 0:
            picture(ax, "s0.png", xx, top + 18.7, h=19.0)
            arrow(ax, (xx, top + 9.0), (xx, top + 7.9), color=TEAL_E, lw=1.0, head=5)
            ax.add_patch(FancyBboxPatch((xx - 6.6, top + 5.2), 13.2, 2.6, boxstyle="round,pad=0,rounding_size=0.7", fc="#E4F4F1", ec=TEAL_E, lw=1.0, zorder=3))
            ax.text(xx - 1.1, top + 6.5, "Vision encoder", ha="center", va="center", fontsize=8.5, color=INK, zorder=4)
            ice(ax, xx + 5.0, top + 6.55, 0.85)
            arrow(ax, (xx, top + 5.0), (xx, top + 3.4), color=TEAL_E, lw=1.0, head=5)
        for k in range(4):
            tok(ax, xx - 2.55 + k * 1.7, top + 1.9, TEAL, TEAL_E, size=1.35, lw=0.9, alpha=1.0 if col == 0 else 0.55)
    ax.text(mx + 3 * cw + 1.7, top + 1.9, "\u22ef", ha="center", va="center", fontsize=11, color=GREY)
    ax.text(mx + cw / 2 + 18.8, top + 18.7, "Correct rotation", ha="left", va="center", fontsize=9, color=INK)
    ax.text(mx + 2 * cw + 2.2, top + 4.0, "other oracle latents", ha="center", va="center", fontsize=8.5, color=GREY, style="italic")
    ax.text(mx + 3 * cw + 4.4, top + 1.9, "Oracle\nlatents", ha="left", va="center", fontsize=9, color=TEAL_E)
    # a "more rows" strip, matching the "more columns" strip on the right
    rh2 = 2.6
    for col in range(4):
        w = cw if col < 3 else 3.4
        ax.add_patch(Rectangle((mx + col * cw, my - rh2), w, rh2, fc="#F1F2F5", ec="white", lw=1.4, zorder=3))
        ax.text(mx + col * cw + w / 2, my - rh2 / 2, "\u22ee" if col < 3 else "\u22f1", ha="center", va="center", fontsize=9, color=GREY, zorder=4)
    ax.text(49.4 + 1.5 * 2.4, my - rh2 / 2, "\u22ee", ha="center", va="center", fontsize=11, color=ORANGE_E, alpha=0.7)
    sx = mx + 3 * cw + 4.4
    ax.text(sx, (top + my - rh2) / 2 + 0.9, r"$B \times N$ similarities", ha="left", va="center", fontsize=9.5, color=INK)
    ax.text(sx, (top + my - rh2) / 2 - 1.6, r"$B$ questions,  $N$ oracle latents", ha="left", va="center", fontsize=8, color=GREY)

    ax.plot([1.5, 106.5], [37.4, 37.4], color=GREY, lw=0.9, ls=(0, (5, 4)))

    # ───────────── Stage 2 ─────────────
    ax.text(1.5, 34.6, "Stage 2 (inference): snap the written latents to the nearest oracle latents",
            fontsize=12, fontweight="bold", color=INK, va="center")
    m = model_row(ax, 7.5, retrieved=True, frozen=True)
    ax.text(31.0, m["yout"] + 2.9, "(1) Written latents", fontsize=9, color=ORANGE_E, ha="right", va="center")
    # discarded marks on the predicted latents
    for x in m["outs"]:
        ax.plot([x - 1.0, x + 1.0], [m["yout"] - 1.0, m["yout"] + 1.0], color="#B23A48", lw=1.3, zorder=8)
        ax.plot([x - 1.0, x + 1.0], [m["yout"] + 1.0, m["yout"] - 1.0], color="#B23A48", lw=1.3, zorder=8)
    ax.text(31.0, m["yout"] - 0.2, "removed after the snap", fontsize=7.5, color="#B23A48", ha="right", va="center", style="italic")

    # dictionary
    dx, dy, rh = 80.5, 9.6, 4.7
    n_rows, hit = 4, 2
    ax.add_patch(FancyBboxPatch((dx - 5.8, dy - 1.2), 19.8, n_rows * rh + 2.2, boxstyle="round,pad=0,rounding_size=1.0", fc="#F3FAF8", ec=TEAL_E, lw=1.1, zorder=2))
    ax.text(dx + 4.1, dy + n_rows * rh + 2.4, "Dictionary: oracle latents of the training set", ha="center", va="center", fontsize=9, color=INK)
    for r in range(n_rows):
        yy = dy + (n_rows - 1 - r) * rh + rh / 2 - 0.1
        picture(ax, f"s{r}.png", dx - 1.4, yy, h=3.9)
        for k in range(4):
            tok(ax, dx + 4.6 + k * 2.4, yy, TEAL, TEAL_E, size=1.9, lw=1.6 if r == hit else 0.8, alpha=1.0 if r == hit else 0.55)
        if r == hit:
            ax.add_patch(FancyBboxPatch((dx - 5.25, yy - rh / 2 + 0.15), 18.6, rh - 0.3, boxstyle="round,pad=0,rounding_size=0.6", fc="none", ec="#2E7D32", lw=1.6, zorder=6))
            hit_y = yy
    ax.text(dx + 14.6, hit_y, "nearest", ha="left", va="center", fontsize=8.5, color="#2E7D32")
    xo0, xo1, yo = m["outs"][0] - 1.3, m["outs"][-1] + 1.3, m["yout"] + 2.0
    xm, yl = (xo0 + xo1) / 2, m["yout"] + 5.6
    ax.plot([xo0, xo0, xo1, xo1], [yo - 0.4, yo, yo, yo - 0.4], color=ORANGE_E, lw=1.0, zorder=5)
    ax.plot([xm, xm, 69.5], [yo, yl, yl], color=ORANGE_E, lw=1.3, zorder=5, solid_capstyle="round", solid_joinstyle="round")
    arrow(ax, (69.5, yl), (dx - 5.9, hit_y + 0.5), color=ORANGE_E, lw=1.3, rad=-0.25)
    ax.text(57.5, yl + 1.3, "(2) Snap: find the nearest oracle latents", fontsize=8.5, color=INK, ha="center", va="center")
    # replacement arrow: retrieved entry -> latent slots, under the bar
    ysl = m["yin"]
    yg = ysl + 2.9                                   # runs in the gap between the bar and the input row
    xs0, xs1 = m["slots"][0] - 1.3, m["slots"][-1] + 1.3
    ax.add_patch(FancyArrowPatch((dx - 5.9, hit_y - 0.9), (66.0, yg), arrowstyle="-", color=TEAL_E, lw=1.6,
                                 connectionstyle="arc3,rad=-0.25", zorder=7))
    ax.plot([66.0, (xs0 + xs1) / 2], [yg, yg], color=TEAL_E, lw=1.6, zorder=7, solid_capstyle="round")
    ax.plot([xs0, xs0, xs1, xs1], [yg - 0.9, yg - 0.5, yg - 0.5, yg - 0.9], color=TEAL_E, lw=1.0, zorder=7)
    arrow(ax, ((xs0 + xs1) / 2, yg), ((xs0 + xs1) / 2, ysl + S / 2 + 0.15), color=TEAL_E, lw=1.6, head=7, z=8)
    ax.text(72.5, ysl - 2.4, "(3) oracle latents replace\nthe written latents", fontsize=8.5, color=TEAL_E, ha="center", va="center")
    # answer
    for x in m["post"]:
        tok(ax, x, m["yout"], BLUE, BLUE_E)
        arrow(ax, (x, m["ybar"] + 4.6), (x, m["yout"] - S / 2 - 0.1), color=BLUE_E, lw=0.9, head=5)
    ax.text(m["post"][0] - 1.4, m["yout"] + 2.9, "(4) Answer", fontsize=9, color=BLUE_E, ha="left", va="center")

    # legend
    ly = -1.4
    items = [(BLUE, BLUE_E, False, "Text embeddings"), (GREEN, GREEN_E, False, "Image embeddings"),
             (ORANGE, ORANGE_E, True, "Written latents"), (TEAL, TEAL_E, False, "Oracle latents"),
             (PALE, PALE_E, True, "Latent start and end")]
    for (fc, ec, dashed, name), lx in zip(items, [3.0, 20.0, 38.0, 54.5, 70.0]):
        tok(ax, lx, ly, fc, ec, dashed=dashed, size=1.9)
        ax.text(lx + 1.7, ly, name, fontsize=8.5, color=INK, va="center")
    fire(ax, 90.3, ly, 0.95); ax.text(92.0, ly, "trained", fontsize=8.5, color=INK, va="center")
    ice(ax, 99.4, ly + 0.05, 0.9); ax.text(101.0, ly, "frozen", fontsize=8.5, color=INK, va="center")

    os.makedirs(os.path.dirname(path_base), exist_ok=True)
    fig.savefig(path_base + ".pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(path_base + ".png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    build(os.path.join(here, "method"))
    print("saved", os.path.join(here, "method.pdf"), "and .png")
