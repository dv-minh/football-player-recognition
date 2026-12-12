"""Debug window: step through a clip with the per-box data written by 06 and the labels. No model runs here."""
import cv2

from src.constants import CHECK_SCALE, EVAL_MIN_IOU, NUMBER_MIN_CONF, VIEW_CLIP_DIR, VIEW_START_FRAME, VIEW_TRAIL_LENGTH
from src.data_utils import clip_files, load_player_labels, load_results, result_files
from src.matching import label_box, match_boxes

WHITE = (255, 255, 255)      # OpenCV colours are (blue, green, red)
RED = (0, 0, 255)
BLACK = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT_SCALE = 0.45            # text is drawn on the shrunk frame, so this is its size on screen
# One colour per track (no red: mistakes, no white: labels). An ID swap shows as a colour jumping to another player
TRACK_COLORS = [(255, 128, 0), (0, 200, 0), (0, 215, 255), (255, 0, 255), (255, 255, 0), (0, 128, 255),
                (180, 105, 255), (128, 128, 0), (0, 100, 0), (255, 0, 128), (0, 255, 128), (128, 0, 128)]

video_path, json_path = clip_files(VIEW_CLIP_DIR)
_, csv_path = result_files(VIEW_CLIP_DIR)
rows_by_frame = load_results(csv_path)
players_by_frame = load_player_labels(json_path)

first_frame_of_track = {}
for frame_idx in sorted(rows_by_frame):
    for row in rows_by_frame[frame_idx]:
        if row["track_id"] not in first_frame_of_track:
            first_frame_of_track[row["track_id"]] = frame_idx


def scaled(x, y):
    """Point in the full frame -> point in the shrunk frame."""
    return int(x * CHECK_SCALE), int(y * CHECK_SCALE)


def track_ids_in(frame_idx):
    track_ids = set()
    for row in rows_by_frame.get(frame_idx, []):
        track_ids.add(row["track_id"])
    return track_ids


def draw_trails(small_frame, frame_idx):
    """Path of each track's box centre over the last VIEW_TRAIL_LENGTH frames."""
    points_of_track = {}
    for past_idx in range(max(frame_idx - VIEW_TRAIL_LENGTH, 0), frame_idx + 1):
        for row in rows_by_frame.get(past_idx, []):
            cx = (row["x1"] + row["x2"]) / 2
            cy = (row["y1"] + row["y2"]) / 2
            points_of_track.setdefault(row["track_id"], []).append(scaled(cx, cy))
    for track_id, points in points_of_track.items():
        color = TRACK_COLORS[track_id % len(TRACK_COLORS)]
        for start, end in zip(points, points[1:]):
            cv2.line(small_frame, start, end, color, 1)


def draw_frame(frame, frame_idx):
    """Shrink the frame, then draw labels, trails, predictions and the header on it."""
    small_frame = cv2.resize(frame, None, fx=CHECK_SCALE, fy=CHECK_SCALE)
    rows = rows_by_frame.get(frame_idx, [])
    players = players_by_frame.get(frame_idx, [])
    pred_boxes = [(row["x1"], row["y1"], row["x2"], row["y2"]) for row in rows]
    label_boxes = [label_box(player) for player in players]
    matches = match_boxes(pred_boxes, label_boxes, EVAL_MIN_IOU)
    matched_labels = set(matches.values())

    # Labels: thin white box, "w#8" under it. A label no prediction matched = missed player, in red
    for label_index, player in enumerate(players):
        x1, y1, x2, y2 = label_boxes[label_index]
        attributes = player["attributes"]
        text = f"{attributes['team_jersey_color'][0]}#{attributes['jersey_number']}"
        color = WHITE
        if label_index not in matched_labels:
            text += " MISSED"
            color = RED
        cv2.rectangle(small_frame, scaled(x1, y1), scaled(x2, y2), color, 1)
        text_x, text_y = scaled(x1, y2)
        cv2.putText(small_frame, text, (text_x, text_y + 14), FONT, TEXT_SCALE, color, 1)

    draw_trails(small_frame, frame_idx)

    # Predictions in the track colour: "id7 w#8 f:3 0.45*" = track, team, voted number, this frame's number + conf,
    # * = this frame voted. The text is red when team or voted number differs from the matched label
    for pred_index, row in enumerate(rows):
        color = TRACK_COLORS[row["track_id"] % len(TRACK_COLORS)]
        cv2.rectangle(small_frame, scaled(row["x1"], row["y1"]), scaled(row["x2"], row["y2"]), color, 2)
        voted = "*" if row["frame_number_conf"] >= NUMBER_MIN_CONF else ""
        text = (f"id{row['track_id']} {row['team'][0]}#{row['number']} "
                f"f:{row['frame_number']} {row['frame_number_conf']:.2f}{voted}")
        text_color = color
        if pred_index in matches:
            attributes = players[matches[pred_index]]["attributes"]
            if row["team"] != attributes["team_jersey_color"] or row["number"] != attributes["jersey_number"]:
                text_color = RED
        text_x, text_y = scaled(row["x1"], row["y1"])
        cv2.putText(small_frame, text, (text_x, text_y - 4), FONT, TEXT_SCALE, text_color, 1)

    # Header: counts, tracks that start or disappear in this frame
    new_ids = []
    for track_id in sorted(track_ids_in(frame_idx)):
        if first_frame_of_track[track_id] == frame_idx:
            new_ids.append(track_id)
    lost_ids = sorted(track_ids_in(frame_idx - 1) - track_ids_in(frame_idx))
    extra_boxes = len(rows) - len(matches)
    header = (f"frame {frame_idx} | pred {len(rows)} | label {len(players)} | "
              f"missed {len(players) - len(matches)} | extra {extra_boxes}")
    cv2.rectangle(small_frame, (0, 0), (small_frame.shape[1], 60), BLACK, -1)    # dark band so the text is readable
    cv2.putText(small_frame, header, (10, 25), FONT, 0.7, WHITE, 2)
    cv2.putText(small_frame, f"new ids {new_ids} | lost ids {lost_ids}", (10, 50), FONT, 0.7, WHITE, 2)
    return small_frame


if __name__ == "__main__":
    cap = cv2.VideoCapture(str(video_path))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idx = VIEW_START_FRAME
    next_frame_to_read = 0
    playing = False

    while 0 <= frame_idx < frame_count:
        if frame_idx != next_frame_to_read:          # jumped back (or start frame): seek
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            break
        next_frame_to_read = frame_idx + 1
        cv2.imshow("view_video", draw_frame(frame, frame_idx))

        # q = quit, a = previous frame, p = play / pause, any other key = next frame
        if playing:
            key = cv2.waitKey(1) & 0xFF
        else:
            key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p"):
            playing = not playing
        if key == ord("a"):
            frame_idx = max(frame_idx - 1, 0)
        else:
            frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
