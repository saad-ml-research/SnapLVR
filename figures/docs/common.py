import sys, os, json
sys.path[:0] = ['/home/claude/lantern_ref', '/home/claude/snaplvr']
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Arc, Circle, Wedge
from PIL import Image
import tetris_keys as tk
from oracle_tools import recolor
plt.rcParams.update({"font.family": "Inter", "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9AA3AF", "axes.labelcolor": "#374151", "xtick.color": "#4B5563", "ytick.color": "#4B5563",
                     "mathtext.fontset": "stix"})
INK, GREY, LINE = "#1F2937", "#6B7280", "#D1D5DB"
OR, ORL, TE, TEL = "#D9692B", "#FBE3D3", "#1F8A7D", "#D3EEEA"
BL, BLL, PU, RED, LG = "#3B6FB6", "#DDE8F6", "#7A5BB5", "#B83A3A", "#F3F4F6"

def canvas(w, h, sx=100):
    f = plt.figure(figsize=(w, h)); a = f.add_axes([0, 0, 1, 1]); a.set_xlim(0, sx); a.set_ylim(0, sx * h / w); a.axis("off"); return f, a
def box(a, x, y, w, h, fc="white", ec=LINE, lw=1.3, r=0.8, z=2, ls="-"):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))
def txt(a, x, y, s, size=12, c=INK, w="normal", ha="center", va="center", z=6, **k):
    return a.text(x, y, s, fontsize=size, color=c, fontweight=w, ha=ha, va=va, zorder=z, **k)
def arr(a, p, q, c=GREY, lw=1.6, rad=0.0, z=5, ls="-", ms=12, style="-|>"):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=c, lw=lw, connectionstyle=f"arc3,rad={rad}", zorder=z, ls=ls, shrinkA=0, shrinkB=0))
def pic(a, im, x, y, w=None, h=None, ec=None, z=3):
    ar = im.width / im.height
    if w is None: w = h * ar
    h = w / ar
    a.imshow(np.asarray(im), extent=(x, x + w, y, y + h), zorder=z, aspect="auto", interpolation="lanczos")
    if ec: a.add_patch(Rectangle((x, y), w, h, fc="none", ec=ec, lw=1.6, zorder=z + 1))
    return w, h
def slots(a, x, y, s, gap, fc, ec, n=8, labels=None, lw=1.4):
    for i in range(n):
        a.add_patch(Rectangle((x + i * (s + gap), y), s, s, fc=fc, ec=ec, lw=lw, zorder=4))
        if labels: txt(a, x + i * (s + gap) + s / 2, y + s / 2, labels[i], 10.5, ec)
    return x + n * s + (n - 1) * gap
def save(f, name):
    f.savefig(name + ".png", dpi=200, facecolor="white"); plt.close(f); print(name, Image.open(name + ".png").size)

_R, _L = tk.load('/tmp/gen/full/train.json'); _D = '/tmp/gen/full'
_first = {}
for i, l in enumerate(_L): _first.setdefault(tk.strip_id(l), i)
def strip(shape, start, step, colour=None):
    im = tk.strip_picture(_R[_first[(shape, start, step)]], _D)
    return im if colour in (None, shape) else recolor(im, tk.COLOR[shape], tk.COLOR[colour])
def q(kind, i):
    R = json.load(open(f'/tmp/gen/{kind}/eval.json')); return R[i], Image.open(f'/tmp/gen/{kind}/' + R[i]["img_path"]).convert("RGB")
