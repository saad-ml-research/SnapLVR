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
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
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
    ax.text(17.5, ybar + 2.3, "Vision-Language Model" + ("  (frozen)" if frozen else "  (trained)"),
            ha="center", va="center", fontsize=10, color=INK, zorder=6)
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
    fig, ax = plt.subplots(figsize=(11.0, 9.1))
    ax.set_xlim(0, 108); ax.set_ylim(-3, 90); ax.axis("off")

    # ───────────── Stage 1 ─────────────
    ax.text(1.5, 87.6, "Stage 1 (training): contrastive supervision of the latents the model predicts",
            fontsize=12, fontweight="bold", color=INK, va="center")
    rows_y = [61.5, 53.0, 44.5]
    ch, cw, mx = 8.5, 14.5, 43.0
    my, top = rows_y[-1] - ch / 2, rows_y[0] + ch / 2
    # questions -> model -> predicted latents
    ax.text(6.9, top + 2.0, "Questions\n(image + text)", ha="center", va="center", fontsize=8.5, color=INK)
    ax.text(18.0, top + 2.0, "Model\n(trained)", ha="center", va="center", fontsize=8.5, color=BAR_E)
    ax.text(31.6, top + 2.0, "Predicted\nlatents", ha="center", va="center", fontsize=8.5, color=ORANGE_E)
    for r, yy in enumerate(rows_y):
        picture(ax, f"q{r}.png", 6.9, yy, h=7.6)
        arrow(ax, (11.2, yy), (14.3, yy), color=INK, lw=1.0, head=5)
        ax.add_patch(FancyBboxPatch((14.5, yy - 2.1), 7.0, 4.2, boxstyle="round,pad=0,rounding_size=1.1", fc=BAR, ec=BAR_E, lw=1.2, zorder=2))
        ax.text(18.0, yy, "VLM", ha="center", va="center", fontsize=10, color=INK, zorder=6)
        arrow(ax, (21.7, yy), (25.4, yy), color=ORANGE_E, lw=1.0, head=5)
        for k in range(4):
            tok(ax, 27.4 + k * 2.8, yy, ORANGE, ORANGE_E, dashed=True, size=2.2, lw=0.9)
        arrow(ax, (37.6, yy), (mx - 0.6, yy), color=ORANGE_E, lw=1.0, head=5)
        for col in range(4):
            w = cw if col < 3 else 5.5
            x0 = mx + col * cw
            pos = col == r
            ax.add_patch(Rectangle((x0, yy - ch / 2), w, ch, fc="#CDEBD0" if pos else "#F1F2F5", ec="white", lw=1.6, zorder=3))
            ax.text(x0 + w / 2, yy, "+" if pos else ("\u2212" if col < 3 else "\u22ef"), ha="center", va="center",
                    fontsize=15 if col < 3 else 11, color="#2E7D32" if pos else GREY, zorder=4)
    # rotation strips -> frozen vision encoder -> oracle latents
    for col in range(3):
        xx = mx + col * cw + cw / 2
        picture(ax, f"s{col}.png", xx, top + 13.6, h=6.6)
        arrow(ax, (xx, top + 9.9), (xx, top + 8.6), color=TEAL_E, lw=1.0, head=5)
        arrow(ax, (xx, top + 5.6), (xx, top + 3.6), color=TEAL_E, lw=1.0, head=5)
        for k in range(4):
            tok(ax, xx - 4.2 + k * 2.8, top + 2.0, TEAL, TEAL_E, size=2.2, lw=0.9)
    ax.text(mx + 3 * cw + 2.75, top + 2.0, "\u22ef", ha="center", va="center", fontsize=11, color=GREY)
    ax.add_patch(FancyBboxPatch((mx + 0.6, top + 5.8), 3 * cw - 1.2, 2.6, boxstyle="round,pad=0,rounding_size=0.7", fc="#E4F4F1", ec=TEAL_E, lw=1.0, zorder=3))
    ax.text(mx + 1.5 * cw, top + 7.1, "Vision encoder  (frozen)", ha="center", va="center", fontsize=9, color=INK, zorder=4)
    ax.text(mx + 3 * cw + 1.2, top + 13.6, "Correct rotation\n(intermediate image)\nof each training\nquestion", ha="left", va="center", fontsize=8.5, color=INK)
    ax.text(mx + 3 * cw + 6.6, top + 2.0, "Oracle\nlatents", ha="left", va="center", fontsize=8.5, color=TEAL_E)
    tx = mx + 3 * cw + 7.0
    ax.text(tx, rows_y[0] + 1.0, "InfoNCE loss", ha="left", va="center", fontsize=11, color=INK, fontweight="bold")
    ax.text(tx, rows_y[0] - 1.2, "(+)  own target\n($-$)  every other\n       training target", ha="left", va="top", fontsize=8.5, color=INK, linespacing=1.35)
    ax.text(tx, rows_y[2] + 1.6, "plus a distance term\nto the own target\n(keeps the scale)", ha="left", va="top", fontsize=8.5, color=GREY, linespacing=1.35)
    ax.text(2.5, 39.0, "The original text and distance losses are kept in a separate pass with oracle latents in the slots.",
            fontsize=7.8, color=GREY, va="center", style="italic")

    ax.plot([1.5, 106.5], [37.4, 37.4], color=GREY, lw=0.9, ls=(0, (5, 4)))

    # ───────────── Stage 2 ─────────────
    ax.text(1.5, 34.6, "Stage 2 (inference): snap the predicted latents to the nearest training target",
            fontsize=12, fontweight="bold", color=INK, va="center")
    m = model_row(ax, 7.5, retrieved=True, frozen=True)
    ax.text(31.0, m["yout"] + 2.9, "(1) Predicted latents", fontsize=9, color=ORANGE_E, ha="right", va="center")
    # discarded marks on the predicted latents
    for x in m["outs"]:
        ax.plot([x - 1.0, x + 1.0], [m["yout"] - 1.0, m["yout"] + 1.0], color="#B23A48", lw=1.3, zorder=8)
        ax.plot([x - 1.0, x + 1.0], [m["yout"] + 1.0, m["yout"] - 1.0], color="#B23A48", lw=1.3, zorder=8)
    ax.text(31.0, m["yout"] - 0.2, "used only as a search key,\nthen discarded", fontsize=7.5, color="#B23A48", ha="right", va="center", style="italic")

    # dictionary
    dx, dy, rh = 80.5, 11.0, 3.25
    n_rows, hit = 5, 2
    ax.add_patch(FancyBboxPatch((dx - 5.6, dy - 1.2), 21.2, n_rows * rh + 2.2, boxstyle="round,pad=0,rounding_size=1.0", fc="#F3FAF8", ec=TEAL_E, lw=1.1, zorder=2))
    ax.text(dx + 5.0, dy + n_rows * rh + 2.6, "Dictionary: oracle latents of the training set", ha="center", va="center", fontsize=9, color=INK)
    for r in range(n_rows):
        yy = dy + (n_rows - 1 - r) * rh + rh / 2 - 0.1
        picture(ax, f"s{r}.png", dx - 2.9, yy, h=2.5)
        for k in range(4):
            tok(ax, dx + 1.6 + k * 2.3, yy, TEAL, TEAL_E, size=1.8, lw=1.6 if r == hit else 0.8, alpha=1.0 if r == hit else 0.55)
        if r == hit:
            ax.add_patch(FancyBboxPatch((dx - 5.0, yy - rh / 2 + 0.2), 15.6, rh - 0.4, boxstyle="round,pad=0,rounding_size=0.6", fc="none", ec="#2E7D32", lw=1.6, zorder=6))
            hit_y = yy
    ax.text(dx + 16.3, hit_y, "nearest", ha="left", va="center", fontsize=8.5, color="#2E7D32")
    xo0, xo1, yo = m["outs"][0] - 1.3, m["outs"][-1] + 1.3, m["yout"] + 2.0
    xm, yl = (xo0 + xo1) / 2, m["yout"] + 5.6
    ax.plot([xo0, xo0, xo1, xo1], [yo - 0.4, yo, yo, yo - 0.4], color=ORANGE_E, lw=1.0, zorder=5)
    ax.plot([xm, xm, 69.5], [yo, yl, yl], color=ORANGE_E, lw=1.3, zorder=5, solid_capstyle="round", solid_joinstyle="round")
    arrow(ax, (69.5, yl), (dx - 5.9, hit_y + 0.5), color=ORANGE_E, lw=1.3, rad=-0.25)
    ax.text(57.5, yl + 1.3, "(2) nearest-neighbour lookup (cosine)", fontsize=8.5, color=INK, ha="center", va="center")
    # replacement arrow: retrieved entry -> latent slots, under the bar
    ysl = m["yin"]
    yg = ysl + 2.9                                   # runs in the gap between the bar and the input row
    xs0, xs1 = m["slots"][0] - 1.3, m["slots"][-1] + 1.3
    ax.add_patch(FancyArrowPatch((dx - 5.9, hit_y - 0.9), (66.0, yg), arrowstyle="-", color=TEAL_E, lw=1.6,
                                 connectionstyle="arc3,rad=-0.25", zorder=7))
    ax.plot([66.0, (xs0 + xs1) / 2], [yg, yg], color=TEAL_E, lw=1.6, zorder=7, solid_capstyle="round")
    ax.plot([xs0, xs0, xs1, xs1], [yg - 0.9, yg - 0.5, yg - 0.5, yg - 0.9], color=TEAL_E, lw=1.0, zorder=7)
    arrow(ax, ((xs0 + xs1) / 2, yg), ((xs0 + xs1) / 2, ysl + S / 2 + 0.15), color=TEAL_E, lw=1.6, head=7, z=8)
    ax.text(73.0, ysl - 0.9, "(3) retrieved latents\nreplace the slots", fontsize=8.5, color=TEAL_E, ha="center", va="center")
    # answer
    for x in m["post"]:
        tok(ax, x, m["yout"], BLUE, BLUE_E)
        arrow(ax, (x, m["ybar"] + 4.6), (x, m["yout"] - S / 2 - 0.1), color=BLUE_E, lw=0.9, head=5)
    ax.text(m["post"][0] - 1.4, m["yout"] + 2.9, "(4) Answer", fontsize=9, color=BLUE_E, ha="left", va="center")

    # legend
    ly = -1.4
    items = [(BLUE, BLUE_E, False, "Text embeddings"), (GREEN, GREEN_E, False, "Image embeddings"),
             (ORANGE, ORANGE_E, True, "Predicted latents"), (TEAL, TEAL_E, False, "Oracle / retrieved latents"),
             (PALE, PALE_E, True, "Latent start and end")]
    for (fc, ec, dashed, name), lx in zip(items, [3.0, 22.0, 42.5, 62.0, 87.0]):
        tok(ax, lx, ly, fc, ec, dashed=dashed, size=1.9)
        ax.text(lx + 1.7, ly, name, fontsize=8.5, color=INK, va="center")

    os.makedirs(os.path.dirname(path_base), exist_ok=True)
    fig.savefig(path_base + ".pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(path_base + ".png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    build(os.path.join(here, "method"))
    print("saved", os.path.join(here, "method.pdf"), "and .png")
