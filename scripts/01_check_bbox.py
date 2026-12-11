import cv2

from src.constants import CHECK_CLIP_DIR, CHECK_SCALE, CHECK_START_FRAME
from src.data_utils import clip_files, load_player_labels, read_frames

GREEN = (0, 255, 0)          # OpenCV colours are (blue, green, red)
WHITE = (255, 255, 255)

video_path, json_path = clip_files(CHECK_CLIP_DIR)
players_by_frame = load_player_labels(json_path)

for frame_idx, frame in read_frames(video_path, CHECK_START_FRAME):
    for player in players_by_frame.get(frame_idx, []):
        x, y, w, h = map(int, player["bbox"])
        team = player["attributes"]["team_jersey_color"]
        number = player["attributes"]["jersey_number"]
        cv2.rectangle(frame, (x, y), (x + w, y + h), GREEN, 3)
        cv2.putText(frame, f"{team} #{number}", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.3, GREEN, 3)

    cv2.putText(frame, f"frame {frame_idx}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, WHITE, 4)
    small_frame = cv2.resize(frame, None, fx=CHECK_SCALE, fy=CHECK_SCALE)
    cv2.imshow("check_bbox", small_frame)

    key = cv2.waitKey(0)     # q = quit, any other key = next frame
    if key == ord("q"):
        break

cv2.destroyAllWindows()
