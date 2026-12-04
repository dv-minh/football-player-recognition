import cv2
from ultralytics import YOLO

from src.constants import (CAT_PLAYER, CHECK_SCALE, DET_CONF, DET_IMGSZ, DETECTOR_PATH, TEST_DET_CLIP_DIR,
                           TEST_DET_START_FRAME)
from src.data_utils import clip_files, load_labels

detector = YOLO(DETECTOR_PATH)
video_path, json_path = clip_files(TEST_DET_CLIP_DIR)
labels = load_labels(json_path)
cap = cv2.VideoCapture(str(video_path))
cap.set(cv2.CAP_PROP_POS_FRAMES, TEST_DET_START_FRAME)
frame_idx = TEST_DET_START_FRAME

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # Ground-truth boxes (from json): white, thick
    players = [ann for ann in labels.get(frame_idx, []) if ann["category_id"] == CAT_PLAYER]
    for ann in players:
        x, y, w, h = map(int, ann["bbox"])
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 6)

    # Predicted boxes: green, thin + confidence
    result = detector.predict(frame, imgsz=DET_IMGSZ, conf=DET_CONF, verbose=False)[0]
    for (x1, y1, x2, y2), conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(frame, f"{conf:.2f}", (int(x1), int(y1) - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    info = f"frame {frame_idx} | label: {len(players)} | pred: {len(result.boxes)}"
    cv2.putText(frame, info, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)
    cv2.imshow("test_detector", cv2.resize(frame, None, fx=CHECK_SCALE, fy=CHECK_SCALE))

    key = cv2.waitKey(0)         # q = quit, any other key = next frame
    if key == ord("q"):
        break
    frame_idx += 1

cap.release()
cv2.destroyAllWindows()