# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Football video: YOLO11 finds players, then a ResNet18 with two heads predicts team (white/black) and jersey number (1–20).

## Commands
- `uv sync`: install. `uv run python main.py`: check CUDA.
- Run a script from the repo root as a module, without `.py`: `uv run python -m scripts.03_train_classifier`. Any other way fails on `from src...`.
- No tests, no lint, no CLI args. Every path and parameter is in `src/constants.py`; add new ones there.

## Traps
- 01, 02b, 03b, 05b open OpenCV windows and block on `waitKey(0)`. Do not run them via Bash.
- `CLS_RESUME` / `DET_RESUME` default to `True`: training starts from the weights in `models/`.
- After changing `TEAMS`, `NUMBERS`, the model or preprocessing, set `CLS_RESUME = False`. Old weights no longer fit.
- `test_transform` is shared by evaluation and `06_run_video`. Changes must stay consistent with `train_transform`.
- A team outside `TEAMS` or a visible number outside `NUMBERS` raises `ValueError` in `PlayerDataset`. Check with `check_coverage`.
- `04` never deletes old files in `data/yolo/`. Clear it before re-running with a new frame step or split.
- `data.yaml` holds an absolute path. Re-run `04` if the project moves.
- Code that calls YOLO `train()` needs `if __name__ == "__main__":` (Windows dataloader workers).

## Reference
- `docs/architecture.md`: pipeline, data format, model, checkpoints, inference. Read it before changing a script.
