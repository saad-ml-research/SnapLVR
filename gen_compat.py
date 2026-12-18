"""Run the LanteRn Tetris generator with the standalone-piece canvas of the RELEASED dataset
(fixed 5 cells; enlarged only when a piece does not fit).

Usage (from the LanteRn checkout, with PYTHONPATH pointing at it):
  python gen_compat.py --output_dir /workspace/data/tetris_ood --held_out --color_intermediate --default_option_colors
"""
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
C.main()
