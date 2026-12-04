import random

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.constants import (CLASSIFIER_PATH, CLS_BATCH_SIZE, CROPS_DIR, NO_NUMBER, NUMBERS, TEAMS, TEST_CLS_N,
                           TEST_CLS_ONLY_WRONG, TEST_CLS_SPLIT)
from src.dataset import PlayerDataset
from src.model import PlayerClassifier

device = "cuda" if torch.cuda.is_available() else "cpu"
model = PlayerClassifier().to(device)
model.load_state_dict(torch.load(CLASSIFIER_PATH, map_location=device))
model.eval()

dataset = PlayerDataset(TEST_CLS_SPLIT, train=False)
loader = DataLoader(dataset, batch_size=CLS_BATCH_SIZE)    # no shuffle: keep the order so it matches dataset.rows

# ----- 1. Predict every image of the split -----
results = []                     # per image: (true_team, pred_team, true_number, pred_number, number_conf)
with torch.no_grad():
    for images, teams, numbers in loader:
        team_out, number_out = model(images.to(device))
        number_conf, number_pred = number_out.softmax(1).max(1)
        team_pred = team_out.argmax(1)
        results += zip(teams.tolist(), team_pred.tolist(), numbers.tolist(), number_pred.tolist(), number_conf.tolist())

# ----- 2. Print results -----
team_correct = sum(t == tp for t, tp, _, _, _ in results)
print(f"Split {TEST_CLS_SPLIT}: {len(results)} images | team_acc {team_correct / len(results):.3f}")

visible = [r for r in results if r[2] != NO_NUMBER]       # only images with a number label (visible)
number_correct = sum(n == np_ for _, _, n, np_, _ in visible)
print(f"number_acc {number_correct / len(visible):.3f} ({len(visible)} visible images)")
print("Per jersey number (correct / total):")
for k, number in enumerate(NUMBERS):
    total = sum(n == k for _, _, n, _, _ in visible)
    if total > 0:
        correct = sum(n == k and np_ == k for _, _, n, np_, _ in visible)
        print(f"  #{number:>2}: {correct:4d} / {total:4d} = {correct / total:.2f}")


# ----- 3. View images: label vs prediction (green = correct, red = wrong) -----
def is_wrong(r):
    team, team_pred, number, number_pred, _ = r
    return team != team_pred or (number != NO_NUMBER and number != number_pred)


indices = [i for i, r in enumerate(results) if is_wrong(r)] if TEST_CLS_ONLY_WRONG else list(range(len(results)))
print(f"Showing images from {len(indices)} images. Any key: new images | q: quit")

while indices:
    columns = []
    for i in random.sample(indices, min(TEST_CLS_N, len(indices))):
        team, team_pred, number, number_pred, conf = results[i]
        image = cv2.resize(cv2.imread(str(CROPS_DIR / TEST_CLS_SPLIT / dataset.rows[i]["file"])), (160, 320))

        text = np.full((52, 160, 3), 255, np.uint8)
        label = f"label: {TEAMS[team]} #{NUMBERS[number] if number != NO_NUMBER else '-'}"
        pred = f"pred: {TEAMS[team_pred]} #{NUMBERS[number_pred]} {conf:.2f}"
        color = (0, 0, 255) if is_wrong(results[i]) else (0, 150, 0)
        cv2.putText(text, label, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.putText(text, pred, (4, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        columns.append(np.vstack([image, text]))
        columns.append(np.full((320 + 52, 6, 3), 255, np.uint8))

    cv2.imshow("test_classifier", np.hstack(columns))
    if cv2.waitKey(0) == ord("q"):
        break

cv2.destroyAllWindows()