# CLAUDE.md

Football video: YOLO11 finds players, a ResNet18 with two heads predicts team and jersey number.

- Run scripts from the repo root: `uv run python -m scripts.<name>`. Do not run 01, 02b, 03b, 05b, 06b (they open windows).
- Read `docs/index.md` before changing code. After a task, update docs as it says.

## How to work
- Think first: state assumptions, ask when unclear, mention a simpler option if there is one.
- Minimum code for the request. Touch only what the task needs and match the existing style.
- Say how the result will be checked, then check it.

## Code style
- Readable over short: keep usual Python / PyTorch / OpenCV names (`x, y, w, h`, `cap`, `f`, `i`), rename only unclear ones.
- At most 2 nested calls per line.
