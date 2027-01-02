# SnapLVR

Contrastive latent supervision and dictionary snapping for latent visual reasoning,
on the LanteRn-Tetris mental-rotation benchmark.

These scripts import the LanteRn code (github.com/GuilhermeViveiros/LanteRn, v1.0.0); they do not copy it.
Run them with `bash run.sh <script.py>`, which sets `PYTHONPATH` to the LanteRn checkout.

## Scripts

| Script | What it does |
| --- | --- |
| `restore.sh` | Sets up an empty machine: packages, LanteRn code, released checkpoint and data |
| `swap_test.sh` | Shape or colour: runs `usable_eval.py` on the colour-swapped test set |
| `palette_run.sh` | Stage 1 on questions where colour says nothing about the shape, then the landing stage, with tests |
| `palette.py` | Oracle latents of every strip in every colour |
| `probe.py` | Linear probe: where in the model the shape and its starting orientation can be read |
| `probe_after.sh` | Runs the probe on three checkpoints after the long run |
| `read_run.sh` | Trains the model to answer from its own latents, with a control run and tests on three question sets |
| `use_test.sh` | Do the latents matter? Empty, average and wrong latents, free generation, and a control trained with empty slots |
| `swap_train.sh` | Closes the shortcut: trains on latents that contradict the text, plus a longer control with average latents |
| `direct_run.sh` | The no-latents control started from the released model instead of after Stage 1 |
| `rot3d/gen_rot3d_two.py` | Harder 3-D questions: two rotations in a row, random colours, no hidden blocks |
| `two_run.sh` | Trains on them with average and with perfect latents, to see whether latents have room to help |
| `stage1_ctrl.sh` | Same length as Stage 1 but without the latent losses, then the no-latents control |
| `plain_long.sh` | Continues that control for twice as long, to see where it levels off |
| `long_run.sh` | Longer Stage 1 on random-colour questions, with a test of every saved checkpoint |
| `speed_test.sh` | Measures training speed and memory for several batch sizes |
| `backup.py` | Copies a checkpoint to a private Hugging Face repo |
| `loop_train.py` | Trainer: authors' recipe, closed loop, frozen reader, contrastive loss on predicted latents |
| `eval_gap.py` | Free-generation evaluation with oracle / own / zeros / random / swapped latents |
| `snap_eval.py` | Accuracy with predicted latents snapped to the nearest training oracle |
| `usable_eval.py` | What the written latents say (shape, start, step, direction) and whether the model uses them; inference only |
| `oracle_geometry.py` | CPU only: how similar the oracle latents are, colour against shape, and where the training loss pushes |
| `tetris_keys.py` | Reads from the pictures which rotation every option and strip shows |
| `hard_retrieval.py` | Latent quality: retrieval overall, by shape, and by rotation within a shape |
| `ood_eval.py` | Own / oracle / snap accuracy on the released, regenerated and held-out-shape test sets |
| `gen_compat.py` | Authors' data generator with the picture layout of the released dataset; `--swap_colors` gives each query shape another shape's colour |
| `check_gen.py` | Compares regenerated data with the released dataset |
| `viz_latents.py` | Similarity heatmaps, latent map, and blended "imagined" strips |
| `paperfold/gen_paperfold.py` | Paper-folding dataset (fold, punch, unfold) in the same record format |
| `rot3d/gen_rot3d.py` | 3-D block-shape mental rotation dataset in the same record format |
| `quick_eval.py` | Accuracy with own, oracle, swapped and zero latents on any test file |
| `train.sh`, `progress.sh`, `run.sh` | Start a training run, check on it, run an evaluation script |

## Results (LanteRn-Tetris, 417 test questions, Qwen2.5-VL-3B)

| Model | Latents at answer time | Accuracy (%) |
| --- | --- | --- |
| Released checkpoint | Predicted | 33.6 |
| Released checkpoint | Predicted, snapped | 29.7 |
| Ours | Predicted | 27.8 |
| Ours | Predicted, snapped | 50.4 |
| Released checkpoint | Oracle | 85.6 |

| Predicted-latent quality | Released | Ours | Chance |
| --- | --- | --- | --- |
| Nearest oracle is its own (%) | 0.5 | 55.4 | 0.7 |
| Nearest oracle has the right shape (%) | 6.2 | 97.1 | 6.3 |
| Right rotation among same-shape oracles (%) | 9.4 | 56.8 | 12.1 |
