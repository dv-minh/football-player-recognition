# Architecture

Reference notes, verified against the code. Design rationale (why torso crop, why 64×64, why frame steps, …) is explained in the Vietnamese guide `huong-dan-toi-gian-v12.html` at the repo root (local only, gitignored).

## Environment

- Torch/torchvision come from the CUDA 13.2 PyTorch index (`pytorch-cu132` in `pyproject.toml`). Target GPU: RTX 3060 12GB.
- `main.py` prints library versions and checks CUDA.

## Data

- Input video: 3840×1200, 25 fps.
- Layout: `data/<split>/<clip>/<clip>.mp4` + `<clip>.json`, splits `train` / `val` / `test`.
- Split by match: every clip of one match must be in the same split (e.g. `Match_2022_3` and `Match_2022_4` both in train). Otherwise val scores are inflated.
- JSON is COCO-style. `images[].file_name` (`frame_000750.PNG`) gives the frame number; `image_id` ≠ frame number. `src/data_utils.load_labels()` returns `{frame_idx: [annotations]}`.
- `bbox` = `[x, y, w, h]` in pixels, top-left corner.
- Only `category_id == CAT_PLAYER` (4) is used; ball (3), cones (1) are ignored.
- Player attributes in `ann["attributes"]`: `team_jersey_color`, `jersey_number`, `number_visible` (`visible` / `partially_visible` / `invisible`), `object_ID`.

## Pipeline

| Script | Reads | Writes / does |
|---|---|---|
| `01_check_bbox` | `CHECK_CLIP_DIR` | Window: GT boxes + `team #number` |
| `02_extract_crops` | all splits, every `CROP_FRAME_STEP` frames | `data/crops/<split>/<clip>_f<frame>_id<object_ID>.jpg` (full-body) + `labels.csv` (`file,team,number,number_visible`) |
| `02b_check_crops` | `PlayerDataset(CHECK_CROPS_SPLIT)` | Window: original crop with torso band, actual model input, taught label (`#-` = not used for number) |
| `03_train_classifier` | crops train/val | `models/classifier.pt`, `models/classifier_last.pt` |
| `03b_test_classifier` | `classifier.pt`, `TEST_CLS_SPLIT` | Prints team_acc, number_acc, per-number accuracy; window green = correct, red = wrong |
| `04_make_yolo_dataset` | all splits, every `YOLO_FRAME_STEP` frames | `data/yolo/images/<split>/*.jpg`, `labels/<split>/*.txt` (`0 xc yc w h`, normalized), `data.yaml` (train/val only) |
| `05_train_detector` | `data/yolo/data.yaml` | `models/detector.pt`, `models/detector_last.pt`, logs in `runs/detector` |
| `05b_test_detector` | `detector.pt`, `TEST_DET_CLIP_DIR` | Window: GT (white, thick) vs prediction (green + conf), counts label/pred |
| `06_run_video` | both models, `RUN_VIDEO_PATH` | `outputs/result.mp4`, `outputs/result.csv` (`frame,x1,y1,x2,y2,team,number`) |
| `check_coverage` | crops `labels.csv` | Visible numbers in train vs val, numbers missing from `NUMBERS` |

- Interactive windows (01, 02b, 03b, 05b): any key = next, `q` = quit. 01 and 05b scale the display by `CHECK_SCALE`.
- `02` rewrites `labels.csv` per split, so stale crops on disk are harmless. `04` writes no index: every file under `data/yolo/images` is used by YOLO.
- `data.yaml` stores the absolute path of `data/yolo`.

## Classifier

- Input (`src/dataset.py`): crop → `crop_torso` (rows `TORSO_TOP`..`TORSO_BOTTOM` = 15%–60% of height) → resize `CLS_IMG_SIZE` 64×64 → ImageNet normalize.
- `train_transform` adds `RandomAffine` (±5°, 5% shift, 0.9–1.1 scale) and `ColorJitter` (brightness/contrast 0.3). No flip (digits), no hue change (team color).
- `test_transform` (no augmentation) is used by val, `03b` and `06_run_video`.
- Labels: team = index in `TEAMS` (`white`=0, `black`=1). Number = index in `NUMBERS` ("1".."20") only when `number_visible == "visible"`, else `NO_NUMBER = -1`. `partially_visible` is excluded on purpose (half digits add noise).
- Model (`src/model.py`): ImageNet ResNet18, `maxpool` → `Identity` (final grid 4×4 instead of 2×2 for 64px input), `fc` → `Identity` (512 features), `team_head` Linear(512, 2), `number_head` Linear(512, 20).
- Loss: CrossEntropy on team for every image + CrossEntropy on number only for `numbers != NO_NUMBER`.
- Training: AdamW, fixed `CLS_LR = 1e-4`, no scheduler. Best model selected by val number_acc.

### Classifier checkpoints

| File | Content | Written | Used by |
|---|---|---|---|
| `classifier.pt` | `state_dict` only | When val number_acc beats the best so far | `03b`, `06` |
| `classifier_last.pt` | model + optimizer + epoch + best_number_acc | End of every epoch | Next `03` run when `CLS_RESUME=True` |

`CLS_RESUME=True`: continues epoch numbering and trains `CLS_EPOCHS` more epochs. Set `False` after changing preprocessing, model, `TEAMS`/`NUMBERS`, or the data substantially.

## Detector

- Fine-tunes `DET_MODEL = yolo11s.pt` (COCO) at `DET_IMGSZ = 1920` (players ≈ 24×51 px; at default 640 they would be ≈ 8×17 px), `DET_BATCH = 4` (lower to 2 on CUDA OOM). Single class 0 = player.
- `DET_RESUME=True` and `models/detector.pt` exists: starts a **new** training run from those weights (epochs counted from 1, fresh optimizer). Otherwise starts from `DET_MODEL`.
- Callback `on_fit_epoch_end` copies ultralytics `best.pt` → `models/detector.pt` and `last.pt` → `models/detector_last.pt` after every epoch. No script reads `detector_last.pt`.
- `runs/detector` is reused every run (`exist_ok=True`).

## Inference (`06_run_video`)

Per frame:
1. YOLO predict (`DET_IMGSZ`, `DET_CONF = 0.25`).
2. Crop every box and classify them in one batch with `test_transform`.
3. Number shown as `?` if softmax confidence < `NUMBER_MIN_CONF = 0.6`. Box color is white or black by team.
4. Write the video frame and CSV rows.

Every frame is predicted independently, so numbers flicker. A tracker (e.g. ByteTrack) + per-ID vote is the planned next step and is not implemented.
