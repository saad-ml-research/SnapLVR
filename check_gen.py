"""Compare regenerated Tetris data with the released dataset: picture sizes, strip sizes, pixel differences."""
import json, os, collections
import numpy as np
from PIL import Image

sets = {"released": ("/workspace/data/tetris", "eval.json"),
        "regen":    ("/workspace/data/tetris_regen", "eval.json"),
        "held_out": ("/workspace/data/tetris_ood/held_out", "held_out.json")}
R = {}
for name, (d, j) in sets.items():
    recs = json.load(open(os.path.join(d, j))); R[name] = (d, recs)
    sizes = collections.Counter(Image.open(os.path.join(d, r["img_path"])).size for r in recs)
    strips = collections.Counter(Image.open(os.path.join(d, r["reasoning_traces"]["intermediate_img_path"])).size for r in recs)
    print(f"{name}: {len(recs)} records | picture sizes {dict(sizes)} | strip sizes {dict(strips.most_common(4))}")


def arr(name, i, key):
    d, recs = R[name]; r = recs[i]
    p = r["img_path"] if key == "img" else r["reasoning_traces"]["intermediate_img_path"]
    return np.asarray(Image.open(os.path.join(d, p)).convert("RGB")).astype(int)


for i in range(3):
    a, b = R["released"][1][i], R["regen"][1][i]
    same_q = (a["shape_C_name"], a["transform_description"], a["answer"]) == (b["shape_C_name"], b["transform_description"], b["answer"])
    for key in ("img", "strip"):
        x, y = arr("released", i, key), arr("regen", i, key)
        diff = float(np.abs(x - y).mean()) if x.shape == y.shape else None
        print(f"record {i} {key}: same question={same_q} shapes {x.shape} vs {y.shape} mean abs pixel diff={diff}")
