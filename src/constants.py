"""Project config: every path and parameter lives here. Scripts only import from this file."""
from pathlib import Path

# ======================= Paths (absolute, built from the project root) =======================
ROOT = Path(__file__).resolve().parent.parent      # project root: src/constants.py -> up 2 levels
DATA_DIR = ROOT / "data"                           # raw clips: data/<split>/<clip>/<clip>.mp4 + <clip>.json
CROPS_DIR = DATA_DIR / "crops"                     # player crops + labels.csv per split (created by 02)
YOLO_DIR = DATA_DIR / "yolo"                       # YOLO images, labels and data.yaml (created by 04)
MODELS_DIR = ROOT / "models"                       # trained weights
RUNS_DIR = ROOT / "runs"                           # YOLO training logs and plots
DETECTOR_RUN_DIR = RUNS_DIR / "detector"           # logs, plots and weights of the current detector run
DETECTOR_RUN_LAST_PATH = DETECTOR_RUN_DIR / "weights" / "last.pt"   # YOLO checkpoint used to resume an unfinished run
OUTPUTS_DIR = ROOT / "outputs"                     # result video + CSV (created by 06)
CLASSIFIER_PATH = MODELS_DIR / "classifier.pt"     # best classifier weights (used by 06)
CLASSIFIER_LAST_PATH = MODELS_DIR / "classifier_last.pt"   # last checkpoint to resume training
DETECTOR_PATH = MODELS_DIR / "detector.pt"         # best player detector (copied from runs/detector after every epoch)

SPLITS = ["train", "val", "test"]

# ======================= Annotation file =======================
PLAYER_CATEGORY_ID = 4                             # category_id of "player" in the json; other objects are ignored

# ======================= 01_check_bbox =======================
CHECK_CLIP_DIR = DATA_DIR / "train" / "Match_1863_1_0_subclip"   # clip folder to view
CHECK_START_FRAME = 0                              # first frame to show
CHECK_SCALE = 0.45                                 # display only: 3840px * 0.45 = 1728px fits a Full HD screen

# ======================= 02_extract_crops =======================
CROP_FRAME_STEP = 5                                # keep 1 frame out of 5 (a number is readable for only ~0.4 s)

# ======================= Classifier input (dataset.py, 02b, 06) =======================
TEAMS = ["white", "black"]                         # classes of the team head
NUMBERS = [str(i) for i in range(1, 21)]           # classes of the number head: "1" .. "20"
NO_NUMBER = -1                                     # number label for crops where the number is not visible
TORSO_TOP, TORSO_BOTTOM = 0.15, 0.6                # keep only this vertical band of a player crop (the torso)
CLS_IMG_SIZE = 64                                  # torso is resized to 64x64 before going into the classifier
IMAGENET_MEAN = [0.485, 0.456, 0.406]              # normalization used by ImageNet-pretrained models
IMAGENET_STD = [0.229, 0.224, 0.225]

# ======================= 02b_check_crops =======================
CHECK_CROPS_SPLIT = "train"                        # which split to look at
CHECK_CROPS_SAMPLES = 8                            # number of samples shown per window
CHECK_CROPS_TRAIN_MODE = True                      # True: with augmentation (as in training) | False: as in eval/video

# ======================= 03_train_classifier =======================
CLS_EPOCHS = 20                                    # epochs to train in THIS run (added on top when resuming)
CLS_BATCH_SIZE = 64
CLS_LR = 1e-4                                      # small learning rate: fine-tuning a pretrained model
CLS_RESUME = True                                  # True: continue from CLASSIFIER_LAST_PATH if it exists | False: from scratch

# ======================= 03b_test_classifier =======================
TEST_CLS_SPLIT = "val"                             # split to test the classifier on
TEST_CLS_SAMPLES = 8                               # number of crops shown per window
TEST_CLS_ONLY_WRONG = False                        # True: only show crops the model got wrong

# ======================= 04_make_yolo_dataset =======================
YOLO_FRAME_STEP = 5                                # keep 1 frame out of 5 for the detector dataset

# ======================= 05_train_detector =======================
DET_MODEL = "yolo11s.pt"                           # COCO-pretrained YOLO to fine-tune (downloaded on first use)
DET_IMGSZ = 1920                                   # YOLO input size: 3840px frame -> 1920px (players ~24x51px)
DET_EPOCHS = 10
DET_BATCH = 4                                      # lower it on "CUDA out of memory"
DET_RESUME = True                                  # True: continue the unfinished run, else a new run from DETECTOR_PATH
                                                   # False: new run from DET_MODEL

# ======================= 05b_test_detector =======================
TEST_DET_CLIP_DIR = DATA_DIR / "test" / "Match_1864_1_0_subclip"   # clip folder to test the detector on
TEST_DET_START_FRAME = 0                           # first frame to show

# ======================= 06_run_video =======================
RUN_SPLIT = "test"                                 # 06 runs on every clip of this split -> outputs/<clip>.mp4 + .csv
DET_CONF = 0.25                                    # 05b: ignore detections with confidence < 0.25 (06 uses the tracker's own thresholds)
TRACKER = ROOT / "configs" / "football_bytetrack.yaml"   # our ByteTrack settings: links boxes of one player across frames
NUMBER_MIN_CONF = 0.6                              # only number predictions at or above this confidence vote

# ======================= 06b_view_video =======================
VIEW_CLIP_DIR = DATA_DIR / "test" / "Match_1864_1_0_subclip"   # clip to view (06 must have run on it)
VIEW_START_FRAME = 0                               # first frame to show
VIEW_TRAIL_LENGTH = 25                             # each track draws its path over the last 25 frames (1 s)

# ======================= 07_evaluate_video =======================
EVAL_SPLIT = "test"                                # evaluate every clip of this split that 06 has processed
EVAL_MIN_IOU = 0.5                                 # a predicted box matches a label box at IoU >= 0.5 (also used by 06b)
