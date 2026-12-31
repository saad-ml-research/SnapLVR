from common import *
f, ax = plt.subplots(figsize=(10, 4.6)); f.subplots_adjust(left=.075, right=.98, top=.76, bottom=.12)
B = [(0, 50.4, "#B4BBC6", "empty slots"), (1.2, 56.4, "#B4BBC6", "average latents"), (1.95, 87.8, OR, "its own latents"), (3.15, 73.9, "#B4BBC6", "average latents"), (3.9, 93.3, OR, "its own latents")]
for x, v, c, s in B:
    ax.bar(x, v, .68, color=c, zorder=3); ax.text(x, v - 3, f"{v:g}%", ha="center", va="top", fontsize=12, fontweight="bold", color="white" if c == OR else INK, zorder=5)
    ax.text(x, 3, s.replace(" latents", "\nlatents").replace("empty slots", "empty\nslots"), ha="center", va="bottom", fontsize=10.5, color="white" if c == OR else INK, zorder=5)
for x0, x1, a, b in ((1.2, 1.95, 56.4, 87.8), (3.15, 3.9, 73.9, 93.3)):
    ax.annotate("", (x0, b), (x0, a), arrowprops=dict(arrowstyle="-|>", color=TE, lw=1.8), zorder=6); ax.plot([x0 - .3, x1 - .34], [b, b], color=TE, lw=1.1, ls=(0, (3, 3)), zorder=4)
    ax.text(x0 - .06, (a + b) / 2, f"+{b - a:.0f}", ha="right", va="center", fontsize=13, fontweight="bold", color=TE)
ax.axhline(33.3, color=RED, lw=1.2, ls=(0, (3, 3)), zorder=4); ax.text(2.55, 35, "guess: 33%", color=RED, fontsize=10, ha="center", va="bottom", zorder=6)
ax.set_xlim(-.5, 4.52); ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 20)); ax.set_yticklabels([f"{t}%" for t in range(0, 101, 20)]); ax.set_xticks([0, 1.575, 3.525]); ax.set_xticklabels(["nce_blank\n", "nce_ctrl\n", "nce_read\n"], fontsize=12.5, color=INK); ax.tick_params(axis="x", length=0)
ax.grid(axis="y", color="#E5E7EB", lw=.8, zorder=0); ax.set_axisbelow(True)
f.text(.03, .925, "The latents matter, but part of the answer comes from the picture and text", fontsize=16, fontweight="bold", color=INK)
f.text(.03, .855, "Accuracy by what is in the latent slots. Colour-swapped test, 417 questions.", fontsize=11.5, color=GREY); save(f, "f7_used")
