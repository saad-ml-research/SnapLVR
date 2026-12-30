from common import *
# ---- F6: accuracy before and after the answer stage
f, ax = plt.subplots(figsize=(10, 5.2)); f.subplots_adjust(left=.075, right=.98, top=.74, bottom=.09)
G = ["Colour-swapped\n(417)", "Original\n(417)", "Unseen shapes\n(500)"]
own = dict(nce_long=[46.0, 47.5, 49.8], nce_ctrl=[87.8, 88.0, 93.6], nce_read=[93.3, 93.5, 97.0])
ora = dict(nce_long=[65.9, 64.7, 66.6], nce_ctrl=[95.0, 95.9, 97.2], nce_read=[95.9, 95.4, 99.6])
C = dict(nce_long="#B4BBC6", nce_ctrl="#8DB3DE", nce_read=OR); L = dict(nce_long="nce_long (before)", nce_ctrl="nce_ctrl (oracle latents only)", nce_read="nce_read (oracle and own latents)")
w = .25
for j, n in enumerate(own):
    for i in range(3):
        x = i + (j - 1) * (w + .03); ax.bar(x, own[n][i], w, color=C[n], zorder=3, label=L[n] if i == 0 else None)
        ax.text(x, own[n][i] - 3, f"{own[n][i]:g}%", ha="center", va="top", fontsize=11, fontweight="bold", color="white" if n == "nce_read" else INK, zorder=5)
        ax.plot([x - w / 2, x + w / 2], [ora[n][i]] * 2, color=TE, lw=3, zorder=6, solid_capstyle="butt", label="with oracle latents" if i == j == 0 else None)
ax.axhline(33.3, color=RED, lw=1.2, ls=(0, (3, 3)), zorder=4, label="floor: 33%")
ax.set_xlim(-.5, 2.5); ax.set_ylim(0, 103); ax.set_yticks(range(0, 101, 20)); ax.set_yticklabels([f"{t}%" for t in range(0, 101, 20)]); ax.set_xticks(range(3)); ax.set_xticklabels(G, fontsize=12, color=INK); ax.tick_params(axis="x", length=0)
ax.grid(axis="y", color="#E5E7EB", lw=.8, zorder=0); ax.set_axisbelow(True)
h, l = ax.get_legend_handles_labels(); o = [l.index(v) for v in (*L.values(), "with oracle latents", "floor: 33%")]
f.legend([h[i] for i in o], [l[i] for i in o], loc="upper left", bbox_to_anchor=(.022, .885), ncol=3, frameon=False, fontsize=10.5, columnspacing=1.6, handlelength=1.5)
f.text(.03, .935, "Training the answer closes most of the gap to the oracle", fontsize=16, fontweight="bold", color=INK); save(f, "f6_answer")
# ---- T9: quick checks during nce_read
f, ax = plt.subplots(figsize=(10, 4.3)); f.subplots_adjust(left=.075, right=.83, top=.80, bottom=.15)
u = [0, 62, 124, 186, 248, 310, 371]
for y, c, mk, n, d in (([72, 84, 90, 93, 95, 95.5, 95], TE, "s", "Oracle", 2.5), ([48, 72.5, 86, 92, 93.5, 94, 93], OR, "D", "Own latents", -3)):
    ax.plot(u, y, color=c, lw=2.4, marker=mk, ms=7, mec="white", mew=1, zorder=4); ax.text(378, y[-1] + d, f"{n}  {y[-1]:g}%", color=c, va="center", fontsize=11.5, fontweight="bold", clip_on=False)
ax.axhline(33.3, color=RED, lw=1.2, ls=(0, (3, 3))); ax.text(368, 31, "floor: 33%", color=RED, fontsize=10.5, ha="right", va="top")
ax.set_xlim(-5, 375); ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 20)); ax.set_yticklabels([f"{t}%" for t in range(0, 101, 20)]); ax.set_xticks(u); ax.set_xlabel("Update of nce_read"); ax.grid(axis="y", color="#E5E7EB", lw=.8)
f.text(.03, .93, "Own-latent accuracy catches up with the oracle in about 200 updates", fontsize=16, fontweight="bold", color=INK); f.text(.03, .865, "Quick check during training: 200 random-colour questions", fontsize=11.5, color=GREY); save(f, "t9_read")
