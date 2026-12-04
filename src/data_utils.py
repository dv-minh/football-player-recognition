import json
import re
from pathlib import Path

from src.constants import DATA_DIR


def list_clips(split):
    """Return the clip folders in data/<split>/  (e.g. data/train/Match_1831_1_0_subclip)"""
    return sorted(folder for folder in (DATA_DIR / split).iterdir() if folder.is_dir())


def clip_files(clip_dir):
    """Clip folder -> (video file, json file). File name = folder name + .mp4 / .json"""
    clip_dir = Path(clip_dir)
    return clip_dir / f"{clip_dir.name}.mp4", clip_dir / f"{clip_dir.name}.json"


def load_labels(json_path):
    """Read the json file, return {frame_number: [annotation, annotation, ...]}"""
    with open(json_path, encoding="utf-8") as f:
        coco = json.load(f)

    # Step 1: image id -> frame number.  E.g. image {"id": 1, "file_name": "frame_000000.PNG"} -> {1: 0}
    frame_of = {}
    for image in coco["images"]:
        frame_of[image["id"]] = int(re.search(r"\d+", image["file_name"]).group())

    # Step 2: group annotations (boxes) by frame number
    labels = {}
    for ann in coco["annotations"]:
        frame = frame_of[ann["image_id"]]
        if frame not in labels:
            labels[frame] = []
        labels[frame].append(ann)
    return labels