# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Football video: YOLO11 finds players, then a ResNet18 with two heads predicts team (white/black) and jersey number (1–20).

## Commands
- `uv sync`: install. `uv run python main.py`: check CUDA.
- Run a script from the repo root as a module, without `.py`: `uv run python -m scripts.03_train_classifier`. Any other way fails on `from src...`.
- No tests, no lint, no CLI args. Every path and parameter is in `src/constants.py`; add new ones there.
- Training (03, 05) takes minutes per epoch. Run it in the background.

## Code style
- Readable beats short. A first-time reader must understand each line without working it out.
- Keep the usual Python / PyTorch / OpenCV conventions: `x, y, w, h`, `x1, y1, x2, y2`, `cap`, `ok, frame`, `frame_idx`, `f` in `with open(...) as f`, `i` for a dataset index, `T` for torchvision transforms, `x` in `forward`, `loss_fn`.
- Rename only names that are unclear outside those conventions (`k`, `t`, `n`, `att`, `labels` for a dict of boxes).
- At most 2 nested calls per line. Split longer chains into named steps.
- A comprehension may have one `for` and one `if`. Otherwise write a plain loop.
- Name colours and magic values: `GREEN = (0, 255, 0)` (OpenCV is BGR).
- Do not add code that is not used. No abstractions for a single use.

## Traps
- 01, 02b, 03b, 05b are the user's manual checks for one step. They open OpenCV windows and block on `waitKey(0)`. Do not run them via Bash; ask the user to run them.
- `CLS_RESUME` / `DET_RESUME` default to `True`. Classifier: continues from `models/classifier_last.pt`. Detector: continues the unfinished run in `runs/detector/`, else a new run from `models/detector.pt`.
- After changing `TEAMS`, `NUMBERS`, the model or preprocessing, set `CLS_RESUME = False`. Old weights no longer fit.
- `test_transform` is shared by evaluation and `06_run_video`. Changes must stay consistent with `train_transform`.
- A team outside `TEAMS` or a visible number outside `NUMBERS` raises `ValueError` in `PlayerDataset`. Check with `check_coverage`.
- `04` never deletes old files in `data/yolo/`. Clear it before re-running with a new frame step or split.
- `data.yaml` holds an absolute path. Re-run `04` if the project moves.
- Code that calls YOLO `train()` needs `if __name__ == "__main__":` (Windows dataloader workers).
- `football_train/` (if present) is a raw copy of the clips. No script reads it; the pipeline uses `data/`.

## Docs
- `README.md`: full guide (every step, design reasons, current status, results history). Read the section of a step before changing it.
- `docs/architecture.md`: technical reference (data format, pipeline, model, checkpoints, inference).
- At the end of every task that changes code, constants, data or results, run the `update-docs` skill (`.claude/skills/update-docs/SKILL.md`). It updates all docs, not only this file.
