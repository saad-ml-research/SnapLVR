"""Run the LanteRn Tetris generator with the standalone-piece canvas of the RELEASED dataset
(fixed 5 cells; enlarged only when a piece does not fit).

Usage (from the LanteRn checkout, with PYTHONPATH pointing at it):
  python gen_compat.py --output_dir /workspace/data/tetris_ood --held_out --color_intermediate --default_option_colors

--swap_colors  In the released data every shape has its own colour, so colour alone gives the shape away. This option
               draws the query shape (and its options and strip) in the colour of another shape; everything else stays
               the same. --random_colors does the same but lets the own colour occur too, so colour says nothing about the
               shape (used for training). The record field "color_owner" names the shape that normally has that colour.
"""
import random
import sys

import synthetic.Tetris.renderer as R
import synthetic.Tetris.analogy_simulator as A
import synthetic.Tetris.create_dataset as C

_orig = R.draw_piece_standalone


def draw_piece_standalone(cells, color, cell_size=40, canvas_cells=None, bg_color=(18, 18, 22)):
    if canvas_cells is None:
        rows = [r for r, c in cells]; cols = [c for r, c in cells]
        span = max(max(rows) - min(rows) + 1, max(cols) - min(cols) + 1)
        canvas_cells = max(5, span)
    return _orig(cells, color, cell_size, canvas_cells, bg_color)


R.draw_piece_standalone = draw_piece_standalone
A.draw_piece_standalone = draw_piece_standalone

MODE = next((m for m in ("--swap_colors", "--random_colors") if m in sys.argv), None)
if MODE:
    sys.argv.remove(MODE)
    _record = C._generate_record

    def _swapped(sample_id, shape_A, rot_A_idx, rot_step, shape_C, *rest):
        pick = [x for x in C.SHAPES if x["name"] != shape_A["name"]
                and not (MODE == "--swap_colors" and x["name"] == shape_C["name"])]
        owner = random.Random(sample_id).choice(pick)  # own random stream: the rest of the picture is unchanged
        rec = _record(sample_id, shape_A, rot_A_idx, rot_step, dict(shape_C, color=owner["color"]), *rest)
        rec["color_owner"] = owner["name"]
        return rec

    C._generate_record = _swapped

C.main()
