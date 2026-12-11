import cv2
from ultralytics import YOLO

from src.constants import CHECK_SCALE, DET_CONF, DET_IMGSZ, DETECTOR_PATH, TEST_DET_CLIP_DIR, TEST_DET_START_FRAME
from src.data_utils import clip_files, load_player_labels, read_frames

GREEN = (0, 255, 0)          # OpenCV colours are (blue, green, red)
WHITE = (255, 255, 255)

detector = YOLO(DETECTOR_PATH)
video_path, json_path = clip_files(TEST_DET_CLIP_DIR)
players_by_frame = load_player_labels(json_path)

for frame_idx, frame in read_frames(video_path, TEST_DET_START_FRAME):
    # Label boxes (from json): white, thick
    players = players_by_frame.get(frame_idx, [])
    for player in players:
        x, y, w, h = map(int, player["bbox"])
        cv2.rectangle(frame, (x, y), (x + w, y + h), WHITE, 6)

    # Predicted boxes: green, thin + confidence
    result = detector.predict(frame, imgsz=DET_IMGSZ, conf=DET_CONF, verbose=False)[0]
    boxes = result.boxes.xyxy.int().tolist()           # [[x1, y1, x2, y2], ...]
    confidences = result.boxes.conf.tolist()
    for box, confidence in zip(boxes, confidences):
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
        cv2.putText(frame, f"{confidence:.2f}", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, GREEN, 2)

    info = f"frame {frame_idx} | label: {len(players)} | pred: {len(boxes)}"
    cv2.putText(frame, info, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, WHITE, 4)
    small_frame = cv2.resize(frame, None, fx=CHECK_SCALE, fy=CHECK_SCALE)
    cv2.imshow("test_detector", small_frame)

    key = cv2.waitKey(0)     # q = quit, any other key = next frame
    if key == ord("q"):
        break

cv2.destroyAllWindows()
