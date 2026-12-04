import cv2

from src.constants import CAT_PLAYER, CHECK_CLIP_DIR, CHECK_SCALE, CHECK_START_FRAME
from src.data_utils import clip_files, load_labels

video_path, json_path = clip_files(CHECK_CLIP_DIR)
labels = load_labels(json_path)
cap = cv2.VideoCapture(str(video_path))
cap.set(cv2.CAP_PROP_POS_FRAMES, CHECK_START_FRAME)
frame_idx = CHECK_START_FRAME

while True:
    ok, frame = cap.read()
    if not ok:
        break

    for ann in labels.get(frame_idx, []):
        if ann["category_id"] != CAT_PLAYER:          # players only: skip ball, cones, ...
            continue
        x, y, w, h = map(int, ann["bbox"])
        att = ann["attributes"]
        text = f"{att['team_jersey_color']} #{att['jersey_number']}"
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(frame, text, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3)

    cv2.putText(frame, f"frame {frame_idx}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)
    cv2.imshow("check_bbox", cv2.resize(frame, None, fx=CHECK_SCALE, fy=CHECK_SCALE))

    key = cv2.waitKey(0)         # wait for a key: q = quit, any other key = next frame
    if key == ord("q"):
        break
    frame_idx += 1

cap.release()
cv2.destroyAllWindows()