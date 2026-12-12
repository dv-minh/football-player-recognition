# Football player recognition

Find every player in a football video, then predict their team (white / black shirt) and jersey number (1–20).

- **Detector**: YOLO11s finds the players in the full frame.
- **Classifier**: ResNet18 with two heads looks at one player's torso and predicts team and number.

![A frame with the ground-truth labels](docs/images/overview_labeled_frame.jpg)

This README is the guide: setup, each step and why it works this way, results. Short technical facts are in `docs/architecture.md`. Rules for Claude Code are in `CLAUDE.md`.

## Contents

1. [Status](#1-status)
2. [Setup](#2-setup)
3. [Project layout](#3-project-layout)
4. [Data](#4-data)
5. [Pipeline](#5-pipeline)
6. [01 Check the labels](#6-01-check-the-labels)
7. [02 Cut out the players](#7-02-cut-out-the-players)
8. [02b See the model input](#8-02b-see-the-model-input)
9. [03 Train the classifier](#9-03-train-the-classifier)
10. [03b Test the classifier](#10-03b-test-the-classifier)
11. [04 Build the YOLO dataset](#11-04-build-the-yolo-dataset)
12. [05 Train the detector](#12-05-train-the-detector)
13. [05b Test the detector](#13-05b-test-the-detector)
14. [06 Run on a video](#14-06-run-on-a-video)
15. [06b Debug a result video](#15-06b-debug-a-result-video)
16. [07 Evaluate the video result](#16-07-evaluate-the-video-result)
17. [Results history](#17-results-history)
18. [Next steps](#18-next-steps)
19. [Troubleshooting](#19-troubleshooting)

## 1. Status

| Part | State | Latest result (val) |
|---|---|---|
| Classifier | Trained, 63 epochs | team_acc 0.965, number_acc **0.803** |
| Detector | Trained, last run stopped at epoch 4/10 | mAP50 **0.986**, mAP50-95 0.816 |
| Video inference + tracking vote | Works (ByteTrack, vote per track and team) | test split (07): team **0.997**, number **0.662** per box (1864: 0.799, 1953: 0.527) |
| Test split | Both clips, evaluated with 07 | 1953: 2.8 tracks per player (tracker loses players), number per frame 0.298 |

## 2. Setup

Needs an NVIDIA GPU with CUDA, Python 3.12 and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync                    # install dependencies
uv run python main.py      # print versions, must show "CUDA available?: True"
```

`pyproject.toml` installs `torch` and `torchvision` from the PyTorch CUDA index (`[tool.uv.sources]`). Without it, uv installs the CPU-only build.

**Run every script from the project root, as a module, without `.py`:**

```powershell
uv run python -m scripts.01_check_bbox
```

Any other way fails on `from src...`.

**All paths and parameters are in `src/constants.py`.** Scripts have no settings of their own. The name prefix tells the step:

| Prefix | Step | Prefix | Step |
|---|---|---|---|
| `CHECK_` | 01 | `YOLO_` | 04 |
| `CROP_` | 02 | `DET_` | 05, 05b, 06 |
| `CHECK_CROPS_` | 02b | `TEST_DET_` | 05b |
| `CLS_` | 03 | `TEST_CLS_` | 03b |
| `RUN_` | 06 | `VIEW_` | 06b |
| `EVAL_` | 07 (and 06b) | | |

## 3. Project layout

```
├── main.py                     # version + CUDA check
├── src/                        # shared code
│   ├── constants.py            # all paths and parameters
│   ├── data_utils.py           # list_clips, clip_files, load_player_labels, read_frames, result_files, load_results
│   ├── dataset.py              # PlayerDataset, crop_torso, train/test_transform
│   ├── matching.py             # iou, match_boxes: prediction <-> label (06b, 07)
│   └── model.py                # PlayerClassifier
├── scripts/                    # the steps, in order
│   ├── 01_check_bbox.py        # (window) view label boxes
│   ├── 02_extract_crops.py
│   ├── 02b_check_crops.py      # (window) view the classifier input
│   ├── 03_train_classifier.py
│   ├── 03b_test_classifier.py  # metrics + (window) view mistakes
│   ├── 04_make_yolo_dataset.py
│   ├── 05_train_detector.py
│   ├── 05b_test_detector.py    # (window) label vs predicted boxes
│   ├── 06_run_video.py
│   ├── 06b_view_video.py       # (window) debug a result: tracks, votes, labels
│   ├── 07_evaluate_video.py
│   └── check_coverage.py       # visible crops per jersey number
├── configs/                    # football_bytetrack.yaml: tracker settings used by 06
├── docs/                       # index.md, architecture.md, images for this README
└── data/ models/ runs/ outputs/   # gitignored
```

**(window)** scripts are manual checks for one step. Any key = next, `q` = quit.

## 4. Data

- Each clip is a folder: `data/<split>/<clip>/<clip>.mp4` + `<clip>.json`. Splits: `train`, `val`, `test`.
- **Split by match**: all clips of one match go in the same split. Otherwise val looks better than it really is.
- The JSON is COCO-style:

```text
"images":      {"id": 751, "file_name": "frame_000750.PNG"}         ← id 751 is frame 750
"annotations": {"image_id": 751, "category_id": 4, "bbox": [747.9, 381.8, 43.2, 96.8],
                "attributes": {"team_jersey_color": "white", "jersey_number": "2",
                               "number_visible": "invisible", "object_ID": ..., "occluded": ...}}
```

- `image_id` is **not** the frame number. The frame number is in `file_name`.
- `bbox = [x, y, w, h]` in pixels, `(x, y)` = top-left corner, y points down.
- Only players are used (`category_id == PLAYER_CATEGORY_ID`). Ball and cones are ignored.
- `number_visible` is `visible`, `partially_visible` or `invisible`.

`src/data_utils.py` handles this:

| Function | Returns |
|---|---|
| `list_clips(split)` | clip folders of a split |
| `clip_files(clip_dir)` | `(<clip>.mp4, <clip>.json)` |
| `load_player_labels(json_path)` | player annotations by frame: `{frame_idx: [annotation, ...]}` |
| `read_frames(video_path, start_frame=0)` | `(frame_idx, frame)` for each frame |
| `result_files(clip_dir)` | `(outputs/<clip>.mp4, outputs/<clip>.csv)` written by 06 |
| `load_results(csv_path)` | 06 csv rows by frame: `{frame_idx: [row, ...]}` |

## 5. Pipeline

```mermaid
flowchart TB
  subgraph TRAIN["Training"]
    D[(data)] --> S02[02 crops] --> S03[03 classifier] --> CP[(classifier.pt)]
    D --> S04[04 YOLO dataset] --> S05[05 detector] --> DP[(detector.pt)]
  end
  subgraph RUN["06 run video, per frame"]
    V[Frame] --> DET[Detector + ByteTrack] --> CROP[Crop each box] --> CLS[Classifier] --> VOTE[Vote number per track] --> OUT[Video + CSV]
  end
  OUT --> VIEW[06b debug window]
  OUT --> EVAL[07 metrics vs labels]
```

| Step | Writes |
|---|---|
| 02 | `data/crops/<split>/*.jpg` + `labels.csv` |
| 03 | `models/classifier.pt`, `models/classifier_last.pt` |
| 04 | `data/yolo/images`, `labels`, `data.yaml` |
| 05 | `models/detector.pt`, logs in `runs/detector/` |
| 06 | `outputs/<clip>.mp4`, `outputs/<clip>.csv` per clip of `RUN_SPLIT` |
| 07 | prints only |

### Commands, in order

Run from the project root. Steps marked *(check)* open a window and are optional.

```powershell
uv run python main.py                              # check the setup (CUDA)
uv run python -m scripts.01_check_bbox             # (check) label boxes on a clip
uv run python -m scripts.02_extract_crops          # cut out every player
uv run python -m scripts.02b_check_crops           # (check) what the classifier sees
uv run python -m scripts.check_coverage            # visible crops per jersey number
uv run python -m scripts.03_train_classifier       # train the classifier
uv run python -m scripts.03b_test_classifier       # (check) classifier metrics + mistakes
uv run python -m scripts.04_make_yolo_dataset      # frames + YOLO labels
uv run python -m scripts.05_train_detector         # train the detector
uv run python -m scripts.05b_test_detector         # (check) label vs predicted boxes
uv run python -m scripts.06_run_video              # result video + CSV per test clip
uv run python -m scripts.06b_view_video           # (check) step through a result: tracks, votes, labels
uv run python -m scripts.07_evaluate_video        # scores of the result vs labels
```

Classifier (02 → 03b) and detector (04 → 05b) are independent: either can be done first. 06 needs both models. 06b and 07 need the csv of 06 and run no model.

## 6. 01 Check the labels

```powershell
uv run python -m scripts.01_check_bbox
```

Shows clip `CHECK_CLIP_DIR` frame by frame with the label boxes (`white #7`). `CHECK_SCALE` only shrinks the window to fit the screen.

![01 window](docs/images/check_bbox_window.jpg)

Check that boxes fit the players and the labels match the shirts. Hardest to spot: labels a few frames late, so boxes trail behind running players.

![Left: correct. Right: labels 3 frames late](docs/images/label_lag.jpg)

## 7. 02 Cut out the players

```powershell
uv run python -m scripts.02_extract_crops
```

The classifier answers for **one** player, so each label box is cut out with its label.

![A box cut into a 43×96 crop](docs/images/crop_example.jpg)

- Keeps 1 frame out of `CROP_FRAME_STEP` (5).
- Saves full-body crops and `labels.csv`:

```text
file,team,number,number_visible
<clip>_f750_id6.jpg,white,2,invisible
<clip>_f750_id2.jpg,black,5,visible
```

- The torso is cut later in `dataset.py`, so changing it does not need a new run of 02.
- 02 rewrites `labels.csv`, so old crops left on disk are ignored.

![Top: number visible. Middle: partly. Bottom: not visible](docs/images/number_visibility.jpg)

**Why step 5, not 25 (1 per second):** a number is readable only briefly, when the player faces toward or away from the camera. On one clip, the median "number visible" moment was 9 frames (0.36 s), and most were under 1 s. One frame per second would miss most of them:

| Step | Crops / clip | `visible` crops / clip |
|---|---|---|
| 1 | 14,881 | 2,824 |
| 5 | 2,977 | 576 |
| 25 | 596 | 115 |

![Same player: f750, f752, f754 almost identical; turned away by f776](docs/images/consecutive_frames.jpg)

Near-identical crops do not hurt. They help less than new ones and make epochs longer. There is no leak into val, because val is another match.

**Occluded players** (`occluded` attribute, one clip):

| `occluded` | Share | Effect |
|---|---|---|
| `no_occluded` | 92% | good |
| `partially_occluded` | 6.4% | mostly fine |
| `highly_occluded` | 1.6% | crop mostly shows another player: noisy label |
| `fully_occluded` | 0.1% | player not visible: wrong label |

![Crops by occlusion level. Row 2: labelled "w#10", but black #3 is the visible player](docs/images/occlusion_levels.jpg)

Not filtered yet. Most heavily occluded crops are `invisible`, so they do not train the number head. Filter them only if 03b shows that most mistakes are occluded crops.

## 8. 02b See the model input

```powershell
uv run python -m scripts.02b_check_crops
```

The model does not see the saved crop. It sees the torso, resized to 64×64, augmented during training. Each column shows:

- **Top**: the crop, with the kept torso band in red.
- **Middle**: the real model input.
- **Bottom**: the label taught. `#-` = used for team only.

`CHECK_CROPS_TRAIN_MODE = True` shows training input (augmented). `False` shows eval/video input.

**Run it after any change to `dataset.py` or the torso settings.**

![02b window](docs/images/check_crops_window.jpg)

Finding: some crops labelled `partially_visible` (`#-`) have a clearly readable number. Labels are not fully consistent. Training on `partially_visible` too is worth a try.

## 9. 03 Train the classifier

```powershell
uv run python -m scripts.03_train_classifier
```

### Problem: the first model memorised players

The first version used full-body crops and got val number_acc ≈ 0.10, which is guessing. Train loss fell to almost 0.

Cause: in one match, each number is worn by one player. Thousands of crops are really about 50 people seen many times. The model learned "this face and these shoes = #5", which fails on a new match. Splitting val by match is what revealed this.

### Fix: make the model read the shirt, not the person

| Technique | Code | Why |
|---|---|---|
| Torso only (15%–60% of height) | `crop_torso`, `TORSO_TOP/BOTTOM` | Removes head, legs, shoes; the number gets bigger |
| Learn numbers only from `visible` | `PlayerDataset.__getitem__` | Half-visible digits ("1" of "10") teach wrong labels. Those crops still train team |
| Augmentation, training only | `train_transform` | Small rotate, shift, zoom, brightness/contrast. No flip (mirrors digits), no hue change (team colour) |

![Top: crop with the torso band. Bottom: torso only](docs/images/torso_crop.jpg)

- **64×64** (`CLS_IMG_SIZE`): about the real torso size, so there is no blur from upscaling and no loss from downscaling.
- **No `maxpool`**: the last feature map is 4×4 instead of 2×2, which keeps more digit detail. It has no weights, so the pretrained model is not affected.
- **Two transforms**: `train_transform` is random. `test_transform` (val, 03b, 06) is fixed, so results are repeatable. **Change both together.**

### Model and training

```mermaid
flowchart LR
  I[Torso 64×64] --> B[ResNet18<br/>pretrained] --> F[512 features]
  F --> T[team_head 512→2] --> LT[team loss<br/>all images]
  F --> N[number_head 512→20] --> LN[number loss<br/>visible only]
```

- Loss = team loss + number loss, where the number loss uses only crops with a visible number.
- AdamW, fixed LR `1e-4`, batch 64. The best epoch is chosen by val number_acc.
- No LR scheduler: it decays to almost 0, which would stop learning when training is resumed.

### Checkpoints and resume

| File | Content | Used by |
|---|---|---|
| `classifier.pt` | best weights only | 03b, 06 |
| `classifier_last.pt` | weights + optimizer + epoch + best score, saved every epoch | next run of 03 |

- `CLS_RESUME = True`: continues from `classifier_last.pt` and trains `CLS_EPOCHS` more. An interrupted run can just be started again.
- **Set `CLS_RESUME = False`** after changing preprocessing, the model, `TEAMS` or `NUMBERS`. Old weights no longer fit.

### Reading the log

Val scores jump between epochs: val has only about 10 players per match, so one player changing prediction moves number_acc by about 10%. When val stops improving and train loss is near 0, stop training and look at the mistakes with 03b.

### Coverage

```powershell
uv run python -m scripts.check_coverage
```

Prints visible crops per number in each split, numbers missing from train, and numbers missing from `NUMBERS`. A number outside `NUMBERS` raises `ValueError` in `PlayerDataset`. Extend `NUMBERS`, then set `CLS_RESUME = False`.

### Ideas if it is not good enough

- **More matches.** This is the root problem: too few different players per number.
- Train on `partially_visible` too.
- Tune `TORSO_TOP` / `TORSO_BOTTOM`, then check with 02b.
- A dedicated jersey-number dataset or text-recognition model.

## 10. 03b Test the classifier

```powershell
uv run python -m scripts.03b_test_classifier
```

Runs `classifier.pt` on all crops of `TEST_CLS_SPLIT` and prints team_acc, number_acc and accuracy per number. Then it shows crops: green = correct, red = wrong. `TEST_CLS_ONLY_WRONG = True` shows only mistakes.

| You see | Meaning |
|---|---|
| One number much worse | Few train crops of it (check_coverage) |
| Similar numbers confused (1/7, 3/8, 6/9) | Small, blurry crops. Tracking will help |
| Mistakes are blurry, occluded, side-on | Data limit, not a model bug |
| **Clear number, still wrong** | What to improve |

## 11. 04 Build the YOLO dataset

```powershell
uv run python -m scripts.04_make_yolo_dataset
```

Keeps 1 frame out of `YOLO_FRAME_STEP`, saves it as `.jpg`, and writes one `.txt` per image:

```text
class  x_center  y_center  width     height     # divided by image size → 0..1
0      0.200391  0.358500  0.011250  0.080667
```

COCO stores `[left, top, w, h]` in pixels. YOLO stores the box centre, scaled to 0..1.

![Boxes redrawn from a generated .txt](docs/images/yolo_label_check.jpg)

- **04 never deletes old files.** YOLO uses every file in `data/yolo/images`. Clear `data/yolo/` before a new run with another step or split.
- `data.yaml` stores an absolute path. Re-run 04 if the project moves.

## 12. 05 Train the detector

```powershell
uv run python -m scripts.05_train_detector
```

Fine-tunes `yolo11s.pt` (pretrained on COCO, already knows "person").

- **`DET_IMGSZ = 1920`**: YOLO shrinks the frame to this width. At the default 640, players would be about 8×17 px, too small. At 1920 they are about 24×51 px.
- **`DET_BATCH`**: lower it on `CUDA out of memory`.
- After every epoch, `best.pt` is copied to `models/detector.pt`, so stopping early still leaves a model.
- **`DET_RESUME = True`**:
  - If the run in `runs/detector/` is unfinished, it continues it: prints `Resuming from epoch 5/10`, keeps the optimizer and learning rate.
  - If that run is finished, it starts a new run from `models/detector.pt` (prints `New run from ...`, epochs start at 1). YOLO can only resume up to the number of epochs set when the run started.
- `DET_RESUME = False`: new run from `yolo11s.pt`.
- Logs and plots go to `runs/detector/`. A new run replaces them; a resumed run appends to them.

YOLO prints P (share of predicted boxes that are correct), R (share of players found) and mAP50 (overall score).

## 13. 05b Test the detector

```powershell
uv run python -m scripts.05b_test_detector
```

Label boxes in thick white, predictions in thin green with confidence, counts at the top.

| You see | Meaning |
|---|---|
| Green inside white | Found |
| White without green | Missed (far, occluded, crowded) |
| Green without white | Extra box, often unlabelled people off the pitch |
| `pred` often > `label` | Raise `DET_CONF` |

## 14. 06 Run on a video

```powershell
uv run python -m scripts.06_run_video
```

Runs on every clip of `RUN_SPLIT` (`test`). A number is readable only on a few frames, so each frame alone gives flickering, often wrong numbers. 06 reads each video twice:

1. **Pass 1**, every frame: YOLO + ByteTrack (`TRACKER` = `configs/football_bytetrack.yaml`, same values as the ultralytics default; edit it there) give boxes with a `track_id` that follows one player. All boxes are classified in one batch. Team is kept per frame. The number probabilities are added to the vote of `(track_id, team)`, only when the top probability is at least `NUMBER_MIN_CONF`.
2. Each `(track_id, team)` gets the number with the highest total, or `?` if it never had a confident reading.
3. **Pass 2**: the video is read again and every box is drawn with that number, so a player also has it on frames where it is hidden.

**Why `(track_id, team)` and not only `track_id`:** ByteTrack matches boxes by position only. When two players cross, it can swap their IDs. On test clip 1864, 2 of 10 tracks swapped halfway, each time between players of different teams. Team per frame is almost always right (0.998), so splitting the vote by team keeps each player's readings apart.

| Test clip 1864, per box | Team | Number |
|---|---|---|
| Each frame alone (`?` counts as wrong) | 0.998 | 0.443 |
| Vote per `track_id` | 0.823 | 0.700 |
| Vote per `(track_id, team)` | 0.998 | 0.799 |

Left: a swap between two players of the **same** team still gives one wrong number for both. Runtime about 1.5 min for 1500 frames.

Output per clip: `outputs/<clip>.mp4` and `outputs/<clip>.csv`. The csv keeps every value of a box, for 06b and 07:

```text
frame,track_id,x1,y1,x2,y2,det_conf,team,team_conf,frame_number,frame_number_conf,number
                              detector  team + conf  this frame's number + conf   voted number
```

 In the video, each player has a box, an ellipse under the feet, the number below the ellipse and `id<track_id>` above the head, all in the team colour. The drawings are blended in at `OVERLAY_ALPHA` (top of 06), so the ball and goal stay visible under them.

## 15. 06b Debug a result video

```powershell
uv run python -m scripts.06b_view_video
```

Steps through clip `VIEW_CLIP_DIR` with what 06 wrote in its csv, next to the labels. No model runs, so it opens fast and shows exactly what the result video used. Run 06 first.

| On screen | Meaning |
|---|---|
| Box in a colour per track | Same colour = same `track_id`. A colour jumping to another player = ID swap |
| Thin line behind a box | Path of the track over the last `VIEW_TRAIL_LENGTH` frames |
| `id7 w#8 f:3 0.45*` | Track 7, team white, voted number 8; this frame alone read 3 with conf 0.45; `*` = this frame voted (conf ≥ `NUMBER_MIN_CONF`) |
| Red text | Team or voted number differs from the matched label |
| Thin white box `w#8` | Label. Red `MISSED` = no prediction matched it |
| Header | Counts (pred, label, missed, extra), track IDs that start or end in this frame |

Keys: any key = next, `a` = previous, `p` = play / pause, `q` = quit. Text is drawn after shrinking by `CHECK_SCALE`, so it stays readable.

## 16. 07 Evaluate the video result

```powershell
uv run python -m scripts.07_evaluate_video
```

Compares the csv of 06 with the labels, for every clip of `EVAL_SPLIT` that 06 has processed, then for all of them. A prediction and a label match when IoU ≥ `EVAL_MIN_IOU` (0.5), one to one.

| Line | Meaning |
|---|---|
| detection recall / precision | Share of labelled players found / share of boxes that are real players |
| team acc | On matched boxes |
| number acc per frame / after vote | `frame_number` vs `number`, on matched boxes, all labels (hidden numbers count). The gap is what the vote adds |
| tracking purity | Share of a track's boxes on its main labelled player. 1.0 = no ID swap |
| tracks per player | 1.0 = each player kept one ID. More = the tracker lost and restarted the player |
| tracks with an ID swap | Each track below 90% purity and the labelled players it followed |

## 17. Results history

Newest first. Add a row after every training or evaluation.

| Date | Change | Result (val) |
|---|---|---|
| 2026-12-12 | 07 on the whole test split (06 now runs per split) | detection R 0.990 / P 0.991, team 0.997, number per frame 0.391 → after vote 0.662, purity 0.904, 1.95 tracks per player. 1953 alone: number 0.527, 2.8 tracks per player |
| 2026-12-11 | 06: ByteTrack + number vote per `(track_id, team)` | test clip 1864 per box: team 0.998, number 0.799 (per frame: 0.998 / 0.443) |
| 2026-12-04 | Detector: new 10-epoch run from `detector.pt`, stopped at epoch 4 | P 0.973, R 0.968, mAP50 0.986, mAP50-95 0.816 |
| 2026-12-04 | Classifier resumed up to epoch 63 | team_acc 0.965, number_acc 0.803 |
| earlier | Torso 64×64 + 3 techniques, LR 1e-4, batch 64, 27 epochs | number_acc 0.716; stuck at 0.60–0.72 from epoch 10 |
| earlier | Same, LR 3e-4, batch 128 | number_acc 0.651; team_acc swung 0.72–0.95 |
| earlier | Full body, `visible` + `partially_visible` | number_acc ≈ 0.10 (memorised players) |

## 18. Next steps

1. Clip 1953: each player is split into ~3 tracks, so votes are spread thin and the number drops to 0.527. Look at it with 06b, then try `track_buffer` in `configs/football_bytetrack.yaml` and re-check with 07.
2. If same-team ID swaps show up: BoT-SORT with ReID (appearance matching), no training needed.
3. If needed: number confusion matrix, filter occluded crops, ignore people off the pitch.
4. Ball detection: the ball is only a few pixels at `imgsz=1920`. Needs tiling (detecting on smaller pieces of the frame).

## 19. Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'src'` | Run from the root: `uv run python -m scripts.<name>` |
| CUDA not available | Check `[tool.uv.sources]` in `pyproject.toml`, then `uv sync` |
| `CUDA out of memory` | Lower `DET_BATCH` or `CLS_BATCH_SIZE` |
| `ValueError: 'xx' is not in list` | Team or number outside `TEAMS` / `NUMBERS`. Run `check_coverage` |
| `size mismatch` loading the classifier | Model or classes changed. Set `CLS_RESUME = False` and retrain |
| YOLO trains on unexpected images | Old files in `data/yolo/`. Clear it and re-run 04 |
| YOLO cannot find the dataset | Project moved. Re-run 04 |
| Detector training crashes at start on Windows | Training code must be inside `if __name__ == "__main__":` |
