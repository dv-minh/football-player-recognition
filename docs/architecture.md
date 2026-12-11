# Architecture

Short technical reference, checked against the code. Reasons and results are in `README.md`.

## Environment

- `torch` / `torchvision` come from the PyTorch CUDA index set in `pyproject.toml` (`[tool.uv.sources]`).
- `main.py` prints library versions and checks CUDA.

## Data

- Layout: `data/<split>/<clip>/<clip>.mp4` + `<clip>.json`. Splits: `train`, `val`, `test`, split by match.
- JSON is COCO-style. The frame number is the digits in `images[].file_name` (`frame_000750.PNG`); `image_id` is not the frame number.
- `bbox = [x, y, w, h]` in pixels, top-left corner.
- Player attributes (`ann["attributes"]`): `team_jersey_color`, `jersey_number`, `number_visible` (`visible` / `partially_visible` / `invisible`), `object_ID`, `occluded`.
- `src/data_utils.py`:
  - `load_player_labels()` returns **player annotations only** (`category_id == PLAYER_CATEGORY_ID`) as `{frame_idx: [annotation, ...]}`.
  - `read_frames(video_path, start_frame)` yields `(frame_idx, frame)` and releases the video when done or stopped.

## Pipeline

| Script | Reads | Writes / does |
|---|---|---|
| `01_check_bbox` | `CHECK_CLIP_DIR` | Window: label boxes + `team #number` |
| `02_extract_crops` | all splits, 1 frame in `CROP_FRAME_STEP` | `data/crops/<split>/<clip>_f<frame>_id<object_ID>.jpg` (full body) + `labels.csv` (`file,team,number,number_visible`) |
| `02b_check_crops` | `PlayerDataset(CHECK_CROPS_SPLIT)` | Window: crop with torso band, model input, taught label (`#-` = team only) |
| `03_train_classifier` | crops train + val | `models/classifier.pt`, `models/classifier_last.pt` |
| `03b_test_classifier` | `classifier.pt`, `TEST_CLS_SPLIT` | Prints team_acc, number_acc, per-number accuracy; window: green = correct, red = wrong |
| `04_make_yolo_dataset` | all splits, 1 frame in `YOLO_FRAME_STEP` | `data/yolo/images/<split>/*.jpg`, `labels/<split>/*.txt` (`0 xc yc w h`, 0..1), `data.yaml` (train + val) |
| `05_train_detector` | `data/yolo/data.yaml` | `models/detector.pt`, logs in `runs/detector` |
| `05b_test_detector` | `detector.pt`, `TEST_DET_CLIP_DIR` | Window: label boxes (white) vs predictions (green + conf) |
| `06_run_video` | both models, `RUN_VIDEO_PATH` | `outputs/result.mp4`, `outputs/result.csv` (`frame,track_id,x1,y1,x2,y2,team,number`) |
| `check_coverage` | crops `labels.csv` | Visible crops per number per split; numbers missing from train or `NUMBERS` |

- Windows (01, 02b, 03b, 05b): any key = next, `q` = quit. 01 and 05b scale the display by `CHECK_SCALE`.
- `02` rewrites `labels.csv`, so stale crops are ignored. `04` writes no index: YOLO uses every file under `data/yolo/images`.
- `data.yaml` stores the absolute path of `data/yolo`.

## Classifier

- Input (`src/dataset.py`): crop → `crop_torso` (rows `TORSO_TOP`..`TORSO_BOTTOM` = 15%–60%) → resize `CLS_IMG_SIZE` (64×64) → ImageNet normalize.
- `train_transform` adds `RandomAffine` (±5°, 5% shift, 0.9–1.1 scale) and `ColorJitter` (brightness/contrast 0.3). No flip, no hue change.
- `test_transform` (no augmentation) is used by val, `03b` and `06`.
- Labels: team = index in `TEAMS`. Number = index in `NUMBERS` only when `number_visible == "visible"`, else `NO_NUMBER = -1`.
- Model (`src/model.py`): ImageNet ResNet18, `maxpool` and `fc` replaced by `Identity` (512 features), `team_head` Linear(512, 2), `number_head` Linear(512, 20).
- Loss: CrossEntropy on team for all images + CrossEntropy on number where `number != NO_NUMBER`.
- Training: AdamW, fixed `CLS_LR`, no scheduler. Best epoch chosen by val number_acc.

| Checkpoint | Content | Written | Used by |
|---|---|---|---|
| `classifier.pt` | `state_dict` | when val number_acc beats the best so far | `03b`, `06` |
| `classifier_last.pt` | model + optimizer + epoch + best_number_acc | every epoch | `03` when `CLS_RESUME=True` |

`CLS_RESUME=True` continues the epoch count and trains `CLS_EPOCHS` more. Set it to `False` after changing preprocessing, the model, `TEAMS`/`NUMBERS`, or the data substantially.

## Detector

- Fine-tunes `DET_MODEL` (`yolo11s.pt`) at `DET_IMGSZ = 1920`, batch `DET_BATCH`. One class: 0 = player.
- `DET_RESUME=True`:
  - `DETECTOR_RUN_LAST_PATH` (`runs/detector/weights/last.pt`) still has an optimizer (run unfinished): `YOLO(last.pt).train(resume=True)` continues the epoch count, optimizer and LR. All train settings come from the checkpoint.
  - Otherwise (YOLO strips the optimizer when a run finishes): a new run from `models/detector.pt` if it exists, epochs from 1.
- `DET_RESUME=False`: a new run from `DET_MODEL`.
- Callback `on_fit_epoch_end` copies ultralytics `best.pt` → `models/detector.pt` after every epoch.
- `runs/detector` (`DETECTOR_RUN_DIR`) is reused every run (`exist_ok=True`). A new run overwrites `last.pt`, so an unfinished run can no longer be resumed after it.

## Inference (`06_run_video`)

Two passes over `RUN_VIDEO_PATH`:
1. Pass 1, per frame: `detector.track(imgsz=DET_IMGSZ, persist=True, tracker=TRACKER)` (ByteTrack; tracker thresholds, not `DET_CONF`). Needs the `lap` package. Crop all boxes, classify them in one batch with `test_transform`. Team = argmax per frame. If the top number softmax ≥ `NUMBER_MIN_CONF`, add the number probabilities to `number_scores[(track_id, team)]`. Boxes are kept in memory per frame.
2. Number of each `(track_id, team)` = argmax of its sum, `?` if it got no votes.
3. Pass 2: read the video again, `draw_player` on a copy of the frame (box, ellipse under the feet, number below it, `id<track_id>` above the head, colour = team), blend the copy in with `cv2.addWeighted` at `OVERLAY_ALPHA`, write the frame and CSV rows.

The vote key includes team because ByteTrack can swap IDs of crossing players; a swap between teams then does not mix their votes.
