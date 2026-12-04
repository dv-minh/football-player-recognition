import csv

import cv2

from src.constants import CAT_PLAYER, CROP_FRAME_STEP, CROPS_DIR, SPLITS
from src.data_utils import clip_files, list_clips, load_labels

for split in SPLITS:
    out_dir = CROPS_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for clip_dir in list_clips(split):
        video_path, json_path = clip_files(clip_dir)
        labels = load_labels(json_path)
        cap = cv2.VideoCapture(str(video_path))
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % CROP_FRAME_STEP == 0:
                for ann in labels.get(frame_idx, []):
                    if ann["category_id"] != CAT_PLAYER:
                        continue
                    x, y, w, h = map(int, ann["bbox"])
                    x, y = max(x, 0), max(y, 0)
                    att = ann["attributes"]
                    file_name = f"{video_path.stem}_f{frame_idx}_id{att['object_ID']}.jpg"
                    cv2.imwrite(str(out_dir / file_name), frame[y:y + h, x:x + w])
                    rows.append([file_name, att["team_jersey_color"], att["jersey_number"], att["number_visible"]])
            frame_idx += 1
        cap.release()
        print(split, video_path.stem, "done")

    with open(out_dir / "labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "team", "number", "number_visible"])
        writer.writerows(rows)
    print(split, ":", len(rows), "images")