"""Compare the result csv of 06 with the labels: detection, team, number (before / after the vote), tracking."""
from collections import Counter

from src.constants import EVAL_MIN_IOU, EVAL_SPLIT
from src.data_utils import clip_files, list_clips, load_player_labels, load_results, result_files
from src.matching import label_box, match_boxes

PURE_TRACK = 0.9             # a track with less than 90% of its boxes on one labelled player is listed (ID swap)


def ratio(part, whole):
    return f"{part / max(whole, 1):.3f}"


def evaluate_clip(rows_by_frame, players_by_frame):
    """Match boxes per frame. Returns the counts and {track_id: Counter(labelled player: matched boxes)}."""
    counts = Counter()
    players_of_track = {}
    for frame_idx, players in players_by_frame.items():
        rows = rows_by_frame.get(frame_idx, [])
        pred_boxes = [(row["x1"], row["y1"], row["x2"], row["y2"]) for row in rows]
        label_boxes = [label_box(player) for player in players]
        matches = match_boxes(pred_boxes, label_boxes, EVAL_MIN_IOU)
        counts["labels"] += len(players)
        counts["preds"] += len(rows)
        counts["matched"] += len(matches)

        for pred_index, label_index in matches.items():
            row = rows[pred_index]
            attributes = players[label_index]["attributes"]
            counts["team_correct"] += row["team"] == attributes["team_jersey_color"]
            counts["frame_number_correct"] += row["frame_number"] == attributes["jersey_number"]
            counts["number_correct"] += row["number"] == attributes["jersey_number"]

            # Player name, e.g. "w#8 (obj 6)": object_ID is the labelled identity, number alone may repeat
            player = f"{attributes['team_jersey_color'][0]}#{attributes['jersey_number']} (obj {attributes['object_ID']})"
            if row["track_id"] not in players_of_track:
                players_of_track[row["track_id"]] = Counter()
            players_of_track[row["track_id"]][player] += 1

    # Tracking: boxes on each track's main player, and how many tracks each player was split into
    tracks_of_player = Counter()
    for track_id, players in players_of_track.items():
        main_player, main_boxes = players.most_common(1)[0]
        counts["main_player_boxes"] += main_boxes
        tracks_of_player[main_player] += 1
    counts["players"] += len(tracks_of_player)
    counts["player_tracks"] += sum(tracks_of_player.values())
    return counts, players_of_track


def print_report(name, counts):
    print(f"\n===== {name} =====")
    print(f"detection : recall {ratio(counts['matched'], counts['labels'])} "
          f"({counts['matched']}/{counts['labels']} labels found) | "
          f"precision {ratio(counts['matched'], counts['preds'])} ({counts['preds'] - counts['matched']} extra boxes)")
    print(f"team      : acc {ratio(counts['team_correct'], counts['matched'])}")
    print(f"number    : acc per frame {ratio(counts['frame_number_correct'], counts['matched'])} | "
          f"after vote {ratio(counts['number_correct'], counts['matched'])}")
    print(f"tracking  : purity {ratio(counts['main_player_boxes'], counts['matched'])} | "
          f"tracks per player {ratio(counts['player_tracks'], counts['players'])}")


def print_impure_tracks(players_of_track):
    """Tracks that followed more than one labelled player: where the tracker swapped IDs."""
    for track_id in sorted(players_of_track):
        players = players_of_track[track_id]
        track_boxes = sum(players.values())
        main_boxes = players.most_common(1)[0][1]
        if main_boxes / track_boxes < PURE_TRACK:
            print(f"  id{track_id}: {track_boxes} boxes -> {dict(players.most_common())}")


total = Counter()
for clip_dir in list_clips(EVAL_SPLIT):
    _, json_path = clip_files(clip_dir)
    _, csv_path = result_files(clip_dir)
    if not csv_path.exists():
        print(f"\nskip {clip_dir.name}: no {csv_path.name}, run 06 on it first")
        continue

    counts, players_of_track = evaluate_clip(load_results(csv_path), load_player_labels(json_path))
    print_report(clip_dir.name, counts)
    print(f"tracks with an ID swap (< {PURE_TRACK:.0%} on one player):")
    print_impure_tracks(players_of_track)
    total.update(counts)

print_report(f"all clips of {EVAL_SPLIT}", total)
