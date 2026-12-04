import cv2

from src.constants import CAT_PLAYER, SPLITS, YOLO_DIR, YOLO_FRAME_STEP
from src.data_utils import clip_files, list_clips, load_labels

for split in SPLITS:
    (YOLO_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
    (YOLO_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    for clip_dir in list_clips(split):
        video_path, json_path = clip_files(clip_dir)
        labels = load_labels(json_path)
        cap = cv2.VideoCapture(str(video_path))
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % YOLO_FRAME_STEP == 0:
                frame_h, frame_w = frame.shape[:2]
                lines = []
                for ann in labels.get(frame_idx, []):
                    if ann["category_id"] != CAT_PLAYER:
                        continue
                    x, y, w, h = ann["bbox"]
                    # YOLO: class  x_center  y_center  width  height  (divided by image size -> 0..1). Class 0 = player
                    lines.append(f"0 {(x + w / 2) / frame_w:.6f} {(y + h / 2) / frame_h:.6f} "
                                 f"{w / frame_w:.6f} {h / frame_h:.6f}")

                name = f"{video_path.stem}_f{frame_idx}"
                cv2.imwrite(str(YOLO_DIR / "images" / split / f"{name}.jpg"), frame)
                (YOLO_DIR / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
            frame_idx += 1
        cap.release()
        print(split, video_path.stem, "done")

(YOLO_DIR / "data.yaml").write_text(
    f"path: {YOLO_DIR.resolve().as_posix()}\n"
    "train: images/train\n"
    "val: images/val\n"
    "names:\n  0: player\n"
)