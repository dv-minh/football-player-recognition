# Docs index

| File | For |
|---|---|
| `README.md` | Setup, run commands, each step and why, status, results history |
| `docs/architecture.md` | Technical reference: data format, pipeline, model, checkpoints, inference |
| `CLAUDE.md` | Short rules for Claude Code |

## Technical notes

- Scripts run from the repo root as modules: `uv run python -m scripts.<name>`. Paths and parameters live in `src/constants.py`.
- 01, 02b, 03b, 05b, 06b open OpenCV windows and wait for a key. They are manual checks.
- `CLS_RESUME` / `DET_RESUME` default to `True`. Set `CLS_RESUME = False` after changing `TEAMS`, `NUMBERS`, the model or preprocessing.
- `test_transform` is used by evaluation and `06_run_video`. Keep it consistent with `train_transform`.
- `04` never deletes old files in `data/yolo/`. Clear it before re-running with a new frame step or split. `data.yaml` holds an absolute path.
- Code that calls YOLO `train()` needs `if __name__ == "__main__":` on Windows.

## Updating docs

- Update only what the change made wrong or missing. Do not document every detail.
- New training or evaluation result: README "Status" and one row in "Results history".
- Keep docs short. One fact in one place.
