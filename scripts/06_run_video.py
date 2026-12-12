import csv

import cv2
import torch
from PIL import Image
from ultralytics import YOLO

from src.constants import (CLASSIFIER_PATH, DET_IMGSZ, DETECTOR_PATH, NUMBER_MIN_CONF, NUMBERS, OUTPUTS_DIR,
                           RUN_SPLIT, TEAMS, TRACKER)
from src.data_utils import RESULT_COLUMNS, clip_files, list_clips, read_frames, result_files
from src.dataset import test_transform
from src.model import PlayerClassifier

WHITE = (255, 255, 255)      # OpenCV colours are (blue, green, red)
BLACK = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
NUMBER_FONT_SCALE = 1.6      # jersey number under the feet
NUMBER_THICKNESS = 3
ID_FONT_SCALE = 0.9          # track ID above the head
LINE_THICKNESS = 2
OVERLAY_ALPHA = 0.6          # opacity of the drawings: 1.0 = solid, lower = the video shows through more


def draw_player(frame, box, team, number, track_id):
    """Box, ellipse under the feet, jersey number below it, track ID above the head, all in the team colour."""
    x1, y1, x2, y2 = box
    color = WHITE if team == "white" else BLACK
    cx = (x1 + x2) // 2
    w = x2 - x1

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, LINE_THICKNESS)

    # Ellipse centred on the feet. The arc from -45 to 235 degrees leaves a gap behind the legs
    ellipse_height = int(0.35 * w)
    cv2.ellipse(frame, (cx, y2), (w, ellipse_height), 0, -45, 235, color, LINE_THICKNESS)

    # Jersey number centred just below the ellipse
    number_text = str(number)
    (text_w, text_h), _ = cv2.getTextSize(number_text, FONT, NUMBER_FONT_SCALE, NUMBER_THICKNESS)
    number_origin = (cx - text_w // 2, y2 + ellipse_height + text_h + 8)
    cv2.putText(frame, number_text, number_origin, FONT, NUMBER_FONT_SCALE, color, NUMBER_THICKNESS)

    # Track ID above the head
    id_text = f"id{track_id}"
    (text_w, _), _ = cv2.getTextSize(id_text, FONT, ID_FONT_SCALE, 2)
    id_origin = (cx - text_w // 2, y1 - 10)
    cv2.putText(frame, id_text, id_origin, FONT, ID_FONT_SCALE, color, 2)


def track_and_classify(video_path):
    """Pass 1: track players, classify every box, add the number scores of confident frames to its vote.
    Team is taken per frame (already ~99.8% correct). The vote key is (track_id, team): when the tracker swaps
    the IDs of two players from different teams, each player's frames still vote for their own number.
    Returns {frame_idx: [row dict, ...]} (all csv columns but the voted number) and {(track_id, team): scores}."""
    detector = YOLO(DETECTOR_PATH)          # a new detector per clip, so the tracker starts with no tracks
    rows_by_frame = {}
    number_scores = {}

    for frame_idx, frame in read_frames(video_path):
        # persist=True keeps the tracks from the previous frame
        result = detector.track(frame, imgsz=DET_IMGSZ, persist=True, tracker=TRACKER, verbose=False)[0]
        rows_by_frame[frame_idx] = []
        if result.boxes.id is None:              # no tracked player in this frame
            continue
        boxes = result.boxes.xyxy.int().tolist()           # [[x1, y1, x2, y2], ...]
        track_ids = result.boxes.id.int().tolist()
        det_confs = result.boxes.conf.tolist()

        # Crop every player, classify all of them in one batch
        crop_tensors = []
        for x1, y1, x2, y2 in boxes:
            crop = frame[y1:y2, x1:x2]
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)        # OpenCV reads BGR, the classifier uses RGB
            crop_tensors.append(test_transform(Image.fromarray(crop_rgb)))
        batch = torch.stack(crop_tensors).to(device)

        with torch.no_grad():
            team_logits, number_logits = classifier(batch)
        team_probs = team_logits.softmax(1).cpu()
        number_probs = number_logits.softmax(1).cpu()

        for player_index, track_id in enumerate(track_ids):
            x1, y1, x2, y2 = boxes[player_index]
            team_conf, team_index = team_probs[player_index].max(0)
            number_conf, number_index = number_probs[player_index].max(0)
            team = TEAMS[team_index]
            rows_by_frame[frame_idx].append({
                "frame": frame_idx, "track_id": track_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "det_conf": round(det_confs[player_index], 3),
                "team": team, "team_conf": round(team_conf.item(), 3),
                "frame_number": NUMBERS[number_index],        # this frame's own reading, before the vote
                "frame_number_conf": round(number_conf.item(), 3),
            })

            # Vote: only frames where the number is read with confidence
            vote_key = (track_id, team)
            if vote_key not in number_scores:
                number_scores[vote_key] = torch.zeros(len(NUMBERS))
            if number_conf >= NUMBER_MIN_CONF:
                number_scores[vote_key] += number_probs[player_index]

        if (frame_idx + 1) % 100 == 0:
            print("pass 1: processed", frame_idx + 1, "frames")
    return rows_by_frame, number_scores


def vote_numbers(number_scores):
    """Final number of each (track_id, team): highest total score, '?' if never read with confidence."""
    number_of_key = {}
    for vote_key, scores in number_scores.items():
        if scores.sum() > 0:
            number_of_key[vote_key] = NUMBERS[scores.argmax()]
        else:
            number_of_key[vote_key] = "?"
    return number_of_key


def write_video_and_csv(video_path, rows_by_frame, number_of_key, out_video_path, out_csv_path):
    """Pass 2: read the video again, draw the final labels, write the result video + CSV."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    video_codec = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(str(out_video_path), video_codec, fps, (frame_width, frame_height))
    csv_file = open(out_csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.DictWriter(csv_file, fieldnames=RESULT_COLUMNS)
    csv_writer.writeheader()

    for frame_idx, frame in read_frames(video_path):
        overlay = frame.copy()       # draw on a copy, then blend it in so the ball and goal stay visible under the drawings
        for row in rows_by_frame[frame_idx]:
            row["number"] = number_of_key[(row["track_id"], row["team"])]
            box = (row["x1"], row["y1"], row["x2"], row["y2"])
            draw_player(overlay, box, row["team"], row["number"], row["track_id"])
            csv_writer.writerow(row)

        frame = cv2.addWeighted(overlay, OVERLAY_ALPHA, frame, 1 - OVERLAY_ALPHA, 0)
        video_writer.write(frame)
        if (frame_idx + 1) % 100 == 0:
            print("pass 2: written", frame_idx + 1, "frames")

    video_writer.release()
    csv_file.close()


def print_summary(rows_by_frame, number_of_key):
    boxes_total = 0
    boxes_with_number = 0            # confident number on their own frame (before the vote)
    boxes_with_number_after_vote = 0
    for rows in rows_by_frame.values():
        for row in rows:
            boxes_total += 1
            if row["frame_number_conf"] >= NUMBER_MIN_CONF:
                boxes_with_number += 1
            if row["number"] != "?":
                boxes_with_number_after_vote += 1
    print("(track_id, team) groups:", len(number_of_key), "| boxes:", boxes_total)
    print(f"boxes with a number: before vote {boxes_with_number / max(boxes_total, 1):.1%}, "
          f"after vote {boxes_with_number_after_vote / max(boxes_total, 1):.1%}")


device = "cuda" if torch.cuda.is_available() else "cpu"
classifier = PlayerClassifier().to(device)
classifier.load_state_dict(torch.load(CLASSIFIER_PATH, map_location=device))
classifier.eval()
OUTPUTS_DIR.mkdir(exist_ok=True)

for clip_dir in list_clips(RUN_SPLIT):
    print("Clip:", clip_dir.name)
    video_path, _ = clip_files(clip_dir)
    out_video_path, out_csv_path = result_files(clip_dir)

    rows_by_frame, number_scores = track_and_classify(video_path)
    number_of_key = vote_numbers(number_scores)
    write_video_and_csv(video_path, rows_by_frame, number_of_key, out_video_path, out_csv_path)
    print_summary(rows_by_frame, number_of_key)
    print("Done:", out_video_path, out_csv_path)
