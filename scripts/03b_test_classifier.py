import random

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.constants import (CLASSIFIER_PATH, CLS_BATCH_SIZE, CROPS_DIR, NO_NUMBER, NUMBERS, TEAMS, TEST_CLS_ONLY_WRONG,
                           TEST_CLS_SAMPLES, TEST_CLS_SPLIT)
from src.dataset import PlayerDataset, number_to_text
from src.model import PlayerClassifier

RED = (0, 0, 255)            # OpenCV colours are (blue, green, red)
GREEN = (0, 150, 0)
BLACK = (0, 0, 0)
WHITE_PIXEL = 255

device = "cuda" if torch.cuda.is_available() else "cpu"
model = PlayerClassifier().to(device)
model.load_state_dict(torch.load(CLASSIFIER_PATH, map_location=device))
model.eval()

dataset = PlayerDataset(TEST_CLS_SPLIT, train=False)
loader = DataLoader(dataset, batch_size=CLS_BATCH_SIZE)    # no shuffle: results stay in the order of dataset.rows

# ----- 1. Predict every image of the split -----
true_teams, predicted_teams = [], []
true_numbers, predicted_numbers, number_confidences = [], [], []
with torch.no_grad():
    for images, teams, numbers in loader:
        team_logits, number_logits = model(images.to(device))
        number_probabilities = number_logits.softmax(1)
        confidences, number_predictions = number_probabilities.max(1)   # highest probability + its class

        true_teams += teams.tolist()
        predicted_teams += team_logits.argmax(1).tolist()
        true_numbers += numbers.tolist()
        predicted_numbers += number_predictions.tolist()
        number_confidences += confidences.tolist()

image_count = len(true_teams)

# ----- 2. Print results -----
team_correct = 0
for i in range(image_count):
    if predicted_teams[i] == true_teams[i]:
        team_correct += 1
print(f"Split {TEST_CLS_SPLIT}: {image_count} images | team_acc {team_correct / image_count:.3f}")

visible_indices = [i for i in range(image_count) if true_numbers[i] != NO_NUMBER]
number_correct = 0
for i in visible_indices:
    if predicted_numbers[i] == true_numbers[i]:
        number_correct += 1
print(f"number_acc {number_correct / len(visible_indices):.3f} ({len(visible_indices)} visible images)")

print("Per jersey number (correct / total):")
for number_index, number in enumerate(NUMBERS):
    total = 0
    correct = 0
    for i in visible_indices:
        if true_numbers[i] == number_index:
            total += 1
            if predicted_numbers[i] == number_index:
                correct += 1
    if total > 0:
        print(f"  #{number:>2}: {correct:4d} / {total:4d} = {correct / total:.2f}")


# ----- 3. View images: label vs prediction (green = correct, red = wrong) -----
def is_wrong(i):
    team_wrong = predicted_teams[i] != true_teams[i]
    has_visible_number = true_numbers[i] != NO_NUMBER
    number_wrong = has_visible_number and predicted_numbers[i] != true_numbers[i]
    return team_wrong or number_wrong


if TEST_CLS_ONLY_WRONG:
    shown_indices = [i for i in range(image_count) if is_wrong(i)]
else:
    shown_indices = list(range(image_count))
print(f"Showing images from {len(shown_indices)} images. Any key: new images | q: quit")

while shown_indices:
    columns = []
    sample_size = min(TEST_CLS_SAMPLES, len(shown_indices))
    for i in random.sample(shown_indices, sample_size):
        crop_path = CROPS_DIR / TEST_CLS_SPLIT / dataset.rows[i]["file"]
        crop = cv2.imread(str(crop_path))
        crop = cv2.resize(crop, (160, 320))

        true_label = f"label: {TEAMS[true_teams[i]]} #{number_to_text(true_numbers[i])}"
        predicted_label = (f"pred: {TEAMS[predicted_teams[i]]} #{NUMBERS[predicted_numbers[i]]} "
                           f"{number_confidences[i]:.2f}")
        predicted_color = RED if is_wrong(i) else GREEN

        text_area = np.full((52, 160, 3), WHITE_PIXEL, np.uint8)
        cv2.putText(text_area, true_label, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, BLACK, 1)
        cv2.putText(text_area, predicted_label, (4, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, predicted_color, 1)

        column = np.vstack([crop, text_area])
        gap = np.full((column.shape[0], 6, 3), WHITE_PIXEL, np.uint8)       # white gap between columns
        columns.append(column)
        columns.append(gap)

    cv2.imshow("test_classifier", np.hstack(columns))
    key = cv2.waitKey(0)     # q = quit, any other key = new images
    if key == ord("q"):
        break

cv2.destroyAllWindows()
