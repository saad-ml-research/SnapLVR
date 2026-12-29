"""Oracle latents of every strip in every colour: 204 strips x 17 colours.

In the released data each shape has its own colour, so a model can find the right strip from the colour alone.
With every strip present in every colour, the shape itself is needed as well."""
import torch
import tetris_keys as tk
from oracle_tools import recolor
from synthetic.Tetris.pieces import SHAPES
from qwen_vl_utils import process_vision_info


@torch.no_grad()
def build(model, processor, compress, recs, labels, folder, K=8, batch=32):
    """Returns ([(shape, start, step, colour owner)], latents [n, K*D] on the model's device)."""
    ids, rep = [tk.strip_id(x) for x in labels], {}
    for i, s in enumerate(ids):
        rep.setdefault(s, i)
    names = [s["name"] for s in SHAPES]
    keys, out, todo = [], [], []

    def flush():
        msg = [{"role": "assistant", "content": [{"type": "image", "image": im}]} for im in todo]
        images, _ = process_vision_info(msg)
        enc = processor(text=processor.apply_chat_template(msg, tokenize=False), images=images, padding=True, return_tensors="pt")
        out.append(compress(model, latent_values=enc["pixel_values"].to(model.device),
                            latent_grid_thw=enc["image_grid_thw"].to(model.device), latent_size=K).float().flatten(1))
        todo.clear()

    for s in sorted(rep):
        r = recs[rep[s]]
        pic, own = tk.strip_picture(r, folder), r.get("color_owner", s[0])
        for c in names:
            todo.append(pic if c == own else recolor(pic, tk.COLOR[own], tk.COLOR[c]))
            keys.append((*s, c))
            if len(todo) == batch:
                flush()
    if todo:
        flush()
    return keys, torch.cat(out)
