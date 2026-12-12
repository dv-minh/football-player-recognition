import csv
import json
import re
from pathlib import Path

import cv2

from src.constants import DATA_DIR, OUTPUTS_DIR, PLAYER_CATEGORY_ID

RESULT_COLUMNS = ["frame", "track_id", "x1", "y1", "x2", "y2", "det_conf", "team", "team_conf",
                  "frame_number", "frame_number_conf", "number"]
INT_COLUMNS = ["frame", "track_id", "x1", "y1", "x2", "y2"]
FLOAT_COLUMNS = ["det_conf", "team_conf", "frame_number_conf"]


def list_clips(split):
    """Return the clip folders in data/<split>/, sorted by name."""
    clip_dirs = []
    for path in (DATA_DIR / split).iterdir():
        if path.is_dir():
            clip_dirs.append(path)
    return sorted(clip_dirs)


def clip_files(clip_dir):
    """Clip folder -> (video file, json file). File name = folder name + .mp4 / .json"""
    clip_dir = Path(clip_dir)
    video_path = clip_dir / f"{clip_dir.name}.mp4"
    json_path = clip_dir / f"{clip_dir.name}.json"
    return video_path, json_path


def result_files(clip_dir):
    """Clip folder -> (result video, result csv) written by 06: outputs/<clip>.mp4 / .csv"""
    clip_name = Path(clip_dir).name
    return OUTPUTS_DIR / f"{clip_name}.mp4", OUTPUTS_DIR / f"{clip_name}.csv"


def load_results(csv_path):
    """Read a result csv of 06, return the rows grouped by frame: {frame_idx: [row dict, ...]}"""
    rows_by_frame = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for column in INT_COLUMNS:
                row[column] = int(row[column])
            for column in FLOAT_COLUMNS:
                row[column] = float(row[column])
            if row["frame"] not in rows_by_frame:
                rows_by_frame[row["frame"]] = []
            rows_by_frame[row["frame"]].append(row)
    return rows_by_frame


def frame_number_from_file_name(file_name):
    """'frame_000750.PNG' -> 750"""
    digits = re.search(r"\d+", file_name).group()
    return int(digits)


def load_player_labels(json_path):
    """Read the json file, return the player annotations grouped by frame: {frame_idx: [annotation, ...]}"""
    with open(json_path, encoding="utf-8") as f:
        coco = json.load(f)

    # Step 1: image id -> frame number. The image id is NOT the frame number
    frame_number_of_image = {}
    for image in coco["images"]:
        frame_number_of_image[image["id"]] = frame_number_from_file_name(image["file_name"])

    # Step 2: group the player annotations by frame number
    players_by_frame = {}
    for annotation in coco["annotations"]:
        if annotation["category_id"] != PLAYER_CATEGORY_ID:     # skip ball, cones, ...
            continue
        frame_idx = frame_number_of_image[annotation["image_id"]]
        if frame_idx not in players_by_frame:
            players_by_frame[frame_idx] = []
        players_by_frame[frame_idx].append(annotation)
    return players_by_frame


def read_frames(video_path, start_frame=0):
    """Yield (frame_idx, frame) for every frame of the video, starting at start_frame."""
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_idx = start_frame
    try:
        while True:
            ok, frame = cap.read()
            if not ok:                      # end of the video
                break
            yield frame_idx, frame
            frame_idx += 1
    finally:                                     # also runs when the caller stops early (q key)
        cap.release()
