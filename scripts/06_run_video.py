import csv

import cv2
import torch
from PIL import Image
from ultralytics import YOLO

from src.constants import (CLASSIFIER_PATH, DET_CONF, DET_IMGSZ, DETECTOR_PATH, NUMBER_MIN_CONF, NUMBERS, OUTPUTS_DIR,
                           RUN_VIDEO_PATH, TEAMS)
from src.dataset import test_transform
from src.model import PlayerClassifier

device = "cuda" if torch.cuda.is_available() else "cpu"
detector = YOLO(DETECTOR_PATH)
classifier = PlayerClassifier().to(device)
classifier.load_state_dict(torch.load(CLASSIFIER_PATH, map_location=device))
classifier.eval()

OUTPUTS_DIR.mkdir(exist_ok=True)
cap = cv2.VideoCapture(str(RUN_VIDEO_PATH))
fps = cap.get(cv2.CAP_PROP_FPS)
size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
writer = cv2.VideoWriter(str(OUTPUTS_DIR / "result.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
csv_file = open(OUTPUTS_DIR / "result.csv", "w", newline="", encoding="utf-8")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["frame", "x1", "y1", "x2", "y2", "team", "number"])

frame_idx = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break

    # 1. Detect players
    result = detector.predict(frame, imgsz=DET_IMGSZ, conf=DET_CONF, verbose=False)[0]
    boxes = [[int(v) for v in box] for box in result.boxes.xyxy.tolist()]   # [[x1, y1, x2, y2], ...]

    if boxes:
        # 2. Crop every player -> classify them together (1 batch)
        crops = [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes]
        images = torch.stack([test_transform(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops])
        with torch.no_grad():
            team_out, number_out = classifier(images.to(device))
        number_conf, number_idx = number_out.softmax(1).max(1)   # highest probability + its jersey number

        # 3. Draw + write CSV
        for (x1, y1, x2, y2), t, n, conf in zip(boxes, team_out.argmax(1).tolist(),
                                                number_idx.tolist(), number_conf.tolist()):
            team = TEAMS[t]
            number = NUMBERS[n] if conf >= NUMBER_MIN_CONF else "?"
            color = (255, 255, 255) if team == "white" else (0, 0, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.putText(frame, f"#{number}", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
            csv_writer.writerow([frame_idx, x1, y1, x2, y2, team, number])

    writer.write(frame)
    frame_idx += 1
    if frame_idx % 100 == 0:
        print("processed", frame_idx, "frames")

cap.release()
writer.release()
csv_file.close()
print("Done:", OUTPUTS_DIR)