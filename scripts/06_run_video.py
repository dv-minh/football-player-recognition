import csv

import cv2
import torch
from PIL import Image
from ultralytics import YOLO

from src.constants import (CLASSIFIER_PATH, DET_CONF, DET_IMGSZ, DETECTOR_PATH, NUMBER_MIN_CONF, NUMBERS, OUTPUTS_DIR,
                           RUN_VIDEO_PATH, TEAMS)
from src.data_utils import read_frames
from src.dataset import test_transform
from src.model import PlayerClassifier

WHITE = (255, 255, 255)      # OpenCV colours are (blue, green, red)
BLACK = (0, 0, 0)

device = "cuda" if torch.cuda.is_available() else "cpu"
detector = YOLO(DETECTOR_PATH)
classifier = PlayerClassifier().to(device)
classifier.load_state_dict(torch.load(CLASSIFIER_PATH, map_location=device))
classifier.eval()

# Output video with the same fps and size as the input
cap = cv2.VideoCapture(str(RUN_VIDEO_PATH))
fps = cap.get(cv2.CAP_PROP_FPS)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

OUTPUTS_DIR.mkdir(exist_ok=True)
video_codec = cv2.VideoWriter_fourcc(*"mp4v")
video_writer = cv2.VideoWriter(str(OUTPUTS_DIR / "result.mp4"), video_codec, fps, (frame_width, frame_height))
csv_file = open(OUTPUTS_DIR / "result.csv", "w", newline="", encoding="utf-8")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["frame", "x1", "y1", "x2", "y2", "team", "number"])

for frame_idx, frame in read_frames(RUN_VIDEO_PATH):
    # 1. Detect players
    result = detector.predict(frame, imgsz=DET_IMGSZ, conf=DET_CONF, verbose=False)[0]
    boxes = result.boxes.xyxy.int().tolist()           # [[x1, y1, x2, y2], ...]

    if boxes:
        # 2. Crop every player, classify all of them in one batch
        crop_tensors = []
        for x1, y1, x2, y2 in boxes:
            crop = frame[y1:y2, x1:x2]
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)        # OpenCV reads BGR, the classifier uses RGB
            crop_tensors.append(test_transform(Image.fromarray(crop_rgb)))
        batch = torch.stack(crop_tensors).to(device)

        with torch.no_grad():
            team_logits, number_logits = classifier(batch)
        team_indices = team_logits.argmax(1).tolist()
        number_confidences, number_indices = number_logits.softmax(1).max(1)   # highest probability + its class
        number_confidences = number_confidences.tolist()
        number_indices = number_indices.tolist()

        # 3. Draw and write CSV
        for player_index, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            team = TEAMS[team_indices[player_index]]
            if number_confidences[player_index] >= NUMBER_MIN_CONF:
                number = NUMBERS[number_indices[player_index]]
            else:
                number = "?"
            color = WHITE if team == "white" else BLACK
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.putText(frame, f"#{number}", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
            csv_writer.writerow([frame_idx, x1, y1, x2, y2, team, number])

    video_writer.write(frame)
    if (frame_idx + 1) % 100 == 0:
        print("processed", frame_idx + 1, "frames")

video_writer.release()
csv_file.close()
print("Done:", OUTPUTS_DIR)
