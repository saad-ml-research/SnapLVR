import numpy as np
from PIL import Image


def recolor(img, old, new):
    """Strips use three flat tones of the shape's colour; swap those pixels exactly."""
    px = np.asarray(img).copy()
    out = px.copy()
    tones = lambda c: [tuple(c), tuple(min(255, v + 60) for v in c), tuple(max(0, v - 60) for v in c)]
    for a, b in zip(tones(old), tones(new)):
        out[(px == np.array(a)).all(-1)] = b
    changed = float((out != px).any(-1).mean())
    assert changed > 0.02, f"recolouring changed only {changed:.1%} of the strip; its colours are not the expected ones"
    return Image.fromarray(out)
