import csv

import cv2

from src.constants import CROP_FRAME_STEP, CROPS_DIR, SPLITS
from src.data_utils import clip_files, list_clips, load_player_labels, read_frames

for split in SPLITS:
    out_dir = CROPS_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)
    label_rows = []

    for clip_dir in list_clips(split):
        video_path, json_path = clip_files(clip_dir)
        players_by_frame = load_player_labels(json_path)

        for frame_idx, frame in read_frames(video_path):
            if frame_idx % CROP_FRAME_STEP != 0:
                continue
            for player in players_by_frame.get(frame_idx, []):
                x, y, w, h = map(int, player["bbox"])
                x = max(x, 0)          # a box can start slightly outside the frame
                y = max(y, 0)
                crop = frame[y:y + h, x:x + w]      # numpy: rows (y) first, then columns (x)

                attributes = player["attributes"]
                file_name = f"{clip_dir.name}_f{frame_idx}_id{attributes['object_ID']}.jpg"
                cv2.imwrite(str(out_dir / file_name), crop)
                label_rows.append([file_name, attributes["team_jersey_color"], attributes["jersey_number"],
                                   attributes["number_visible"]])
        print(split, clip_dir.name, "done")

    with open(out_dir / "labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "team", "number", "number_visible"])
        writer.writerows(label_rows)
    print(split, ":", len(label_rows), "images")
