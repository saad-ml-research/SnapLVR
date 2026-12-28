"""Label every Tetris question: which rotation each option shows, and what its strip shows.

The released data does not say which rotation each option shows, so it is read from the pictures.
For every question the four options are the four rotations of the query shape, so exactly one option
matches any strip of that shape.

  start  orientation (0-3) of the query shape in the question
  step   rotation named in the text, in quarter turns clockwise (1, 2, 3)
  end    orientation of the correct option = (start + step) % 4
  letter [letter index of the option that shows orientation 0, 1, 2, 3]
"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from synthetic.Tetris.pieces import HELD_OUT_SHAPES, SHAPES, _normalize

ALL = SHAPES + HELD_OUT_SHAPES
ROTS = {s["name"]: {tuple(_normalize(r)): i for i, r in enumerate(s["rotations"])} for s in ALL}
COLOR = {s["name"]: tuple(s["color"]) for s in ALL}


def orientation(px, box, name, n=8):
    x1, y1, x2, _ = box
    size = (x2 - x1 + 1) / n
    at = ((np.arange(n) + 0.5) * size).astype(int)
    lit = px[np.ix_(int(y1) + at, int(x1) + at)].max(-1) > 100
    cells = [tuple(int(v) for v in rc) for rc in np.argwhere(lit)]
    return ROTS[name].get(tuple(_normalize(cells))) if cells else None


def label(rec, folder):
    px = np.asarray(Image.open(os.path.join(folder, rec["img_path"])).convert("RGB"))
    name = rec["shape_C_name"]
    shown = [orientation(px, b, name) for b in rec["bboxs"]]
    if None in shown or sorted(shown) != [0, 1, 2, 3]:
        return None
    step = int(rec["transform_description"].split("°")[0]) // 90
    end = shown["abcd".index(rec["answer"])]
    return {"shape": name, "start": (end - step) % 4, "step": step, "end": end,
            "letter": [shown.index(o) for o in range(4)]}


def load(json_path, workers=16):
    """Records and their labels. Stops if any picture cannot be read."""
    folder = os.path.dirname(os.path.abspath(json_path))
    recs = json.load(open(json_path))
    with ThreadPoolExecutor(workers) as ex:
        labels = list(ex.map(lambda r: label(r, folder), recs))
    bad = sum(x is None for x in labels)
    assert bad == 0, f"{bad} of {len(recs)} questions could not be labelled in {json_path}"
    return recs, labels


def strip_id(x):
    return (x["shape"], x["start"], x["step"])


def strip_picture(rec, folder):
    return Image.open(os.path.join(folder, rec["reasoning_traces"]["intermediate_img_path"])).convert("RGB")


if __name__ == "__main__":
    for path in sys.argv[1:]:
        recs, labels = load(path)
        folder = os.path.dirname(os.path.abspath(path))
        with ThreadPoolExecutor(16) as ex:
            pics = list(ex.map(lambda r: hash(strip_picture(r, folder).tobytes()), recs))
        ids, by_id, by_pic = [strip_id(x) for x in labels], {}, {}
        for i, p in zip(ids, pics):
            by_id.setdefault(i, set()).add(p)
            by_pic.setdefault(p, set()).add(i)
        print(json.dumps({"file": path, "questions": len(recs), "strip_ids": len(by_id), "strip_pictures": len(by_pic),
                          "one_picture_per_id": all(len(v) == 1 for v in by_id.values()),
                          "one_id_per_picture": all(len(v) == 1 for v in by_pic.values())}))
