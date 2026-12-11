import cv2

from src.constants import SPLITS, YOLO_DIR, YOLO_FRAME_STEP
from src.data_utils import clip_files, list_clips, load_player_labels, read_frames

for split in SPLITS:
    images_dir = YOLO_DIR / "images" / split
    labels_dir = YOLO_DIR / "labels" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    for clip_dir in list_clips(split):
        video_path, json_path = clip_files(clip_dir)
        players_by_frame = load_player_labels(json_path)

        for frame_idx, frame in read_frames(video_path):
            if frame_idx % YOLO_FRAME_STEP != 0:
                continue
            frame_height, frame_width = frame.shape[:2]
            label_lines = []
            for player in players_by_frame.get(frame_idx, []):
                x, y, w, h = player["bbox"]
                # YOLO line: class x_center y_center width height, divided by the frame size (0..1). Class 0 = player
                x_center = (x + w / 2) / frame_width
                y_center = (y + h / 2) / frame_height
                relative_width = w / frame_width
                relative_height = h / frame_height
                label_lines.append(f"0 {x_center:.6f} {y_center:.6f} {relative_width:.6f} {relative_height:.6f}")

            name = f"{clip_dir.name}_f{frame_idx}"
            cv2.imwrite(str(images_dir / f"{name}.jpg"), frame)
            (labels_dir / f"{name}.txt").write_text("\n".join(label_lines))
        print(split, clip_dir.name, "done")

(YOLO_DIR / "data.yaml").write_text(
    f"path: {YOLO_DIR.resolve().as_posix()}\n"
    "train: images/train\n"
    "val: images/val\n"
    "names:\n  0: player\n"
)
