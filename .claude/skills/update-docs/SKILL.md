---
name: update-docs
description: Bring every doc of this project up to date after a task. Use at the end of any task that changed code, constants, data, the pipeline, or produced new training/evaluation results, and whenever the user asks to update the docs.
---

# Update the project docs

The docs of this project are more than `CLAUDE.md`. After a task, update **every** doc that the change touches, not only `CLAUDE.md`.

## 1. The docs and what each one owns

| File | Owns | Style |
|---|---|---|
| `README.md` | Full guide for a human: setup, every step, why it is built this way, current status (section 1), results history (section 15), next steps (section 16), troubleshooting (section 17) | Detailed, explains the reasons, real examples and numbers |
| `docs/architecture.md` | Technical reference: data format, pipeline table, classifier/detector details, checkpoints, inference | Short facts, verified against the code, no rationale |
| `CLAUDE.md` | Commands and traps for Claude Code only | Very short. Only what Claude would get wrong without it |
| `src/constants.py` comments | Meaning and unit of every parameter, which step uses it | One line per constant |
| Docstrings / comments in `src/` and `scripts/` | What the code does | Match the code |
| `docs/images/` | Pictures used in `README.md` | Keep only images that README links to |

A fact lives in one place in full. Other files may mention it briefly or link to it. Do not copy long explanations between files.

## 2. Find what changed

```powershell
git status
git diff
git diff --stat HEAD
```

Also recall from the conversation: new training or evaluation results, decisions, and things tried that did not work. Results are not in git (`models/`, `runs/`, `outputs/` are gitignored), so the conversation is the only record.

## 3. Map each change to the docs

| Change | README.md | docs/architecture.md | CLAUDE.md | Other |
|---|---|---|---|---|
| New or changed constant | Step section that uses it; "Where to change things" table if a new prefix | Section of that step | Only if it creates a trap | Comment in `constants.py` |
| New script | Layout (section 3), pipeline table (section 5), new step section, contents list | Pipeline table | Traps if it opens a window or is slow | — |
| Script renamed or removed | Every mention (search with Grep) | Every mention | Every mention | — |
| Preprocessing, augmentation, torso band | 9.2 / 9.3 | Classifier section | Trap about `CLS_RESUME` still true? | — |
| Model architecture | 9.2, 9.4 | Classifier section | — | — |
| Training loop, loss, optimizer, checkpoints | 9.5, 9.6 | Classifier / Detector checkpoints | — | — |
| Detector or YOLO dataset | 11, 12, 13 | Detector section | Traps about `data/yolo/`, `data.yaml` | — |
| Inference / `06_run_video`, tracking | 14, 16 | Inference section | — | — |
| Data: new clips, new split | Section 4 split table, section 1 status | Data section | — | — |
| **New training run or evaluation** | **Section 1 status + new row at the top of section 15** (date, what changed, numbers) | — | — | — |
| A next step done or a new idea | Section 16 | — | — | — |
| New error and its fix | Section 17 | — | Trap if Claude could cause it | — |
| New dependency | Section 2 | Environment | Commands if the install changes | `pyproject.toml` |
| New picture | Link it in README | — | — | Save under `docs/images/` |

## 4. Rules when writing

- Write docs in English. Chat with the user in Vietnamese.
- Check every statement against the current code before writing it. Do not document behaviour from memory.
- Use real numbers from the run (epoch, `team_acc`, `number_acc`, mAP50, image counts). Never invent results. If a number is unknown, write "not measured".
- Dates are absolute (`YYYY-MM-DD`), never "today" or "last week".
- `CLAUDE.md` stays short. Explanations go to `README.md`, facts go to `docs/architecture.md`.
- Keep the README contents list in sync with its headings.

## 5. Final check

1. Search for stale names after renaming or removing anything:
   ```powershell
   git grep -n "<old name>"
   ```
2. Check that every image README links to exists, and every file in `docs/images/` is linked:
   ```powershell
   uv run python -c "import re, pathlib; t = pathlib.Path('README.md').read_text(encoding='utf-8'); used = set(re.findall(r'docs/images/[\w.-]+', t)); have = {p.as_posix() for p in pathlib.Path('docs/images').glob('*')}; print('missing:', used - have, '| unused:', have - used)"
   ```
3. Tell the user which doc files and sections you changed, and anything you could not verify.
