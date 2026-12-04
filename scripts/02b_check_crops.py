import random

import cv2
import numpy as np

from src.constants import (CHECK_CROPS_N, CHECK_CROPS_SPLIT, CHECK_CROPS_TRAIN_MODE, CROPS_DIR, IMAGENET_MEAN,
                           IMAGENET_STD, NO_NUMBER, NUMBERS, TEAMS, TORSO_BOTTOM, TORSO_TOP)
from src.dataset import PlayerDataset

dataset = PlayerDataset(CHECK_CROPS_SPLIT, train=CHECK_CROPS_TRAIN_MODE)


def tensor_to_image(x):
    """Normalized tensor (3, H, W) -> OpenCV image for display (undoes Normalize + ToTensor)."""
    image = x.numpy().transpose(1, 2, 0)                                  # (H, W, 3)
    image = image * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    image = (image.clip(0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


while True:
    columns = []
    for i in random.sample(range(len(dataset)), CHECK_CROPS_N):
        row = dataset.rows[i]

        # Top: original crop + red box = torso band that is kept
        original = cv2.imread(str(CROPS_DIR / CHECK_CROPS_SPLIT / row["file"]))
        h, w = original.shape[:2]
        cv2.rectangle(original, (0, int(h * TORSO_TOP)), (w - 1, int(h * TORSO_BOTTOM)), (0, 0, 255), 1)
        original = cv2.resize(original, (128, 256))

        # Below: the image the model ACTUALLY gets (after crop_torso + resize + augmentation)
        x, team, number = dataset[i]
        model_input = cv2.resize(tensor_to_image(x), (128, 128), interpolation=cv2.INTER_NEAREST)

        # Label the model is taught: team + number ("-" = image not used to learn the number)
        label = f"{TEAMS[team]} #{NUMBERS[number] if number != NO_NUMBER else '-'}"
        text = np.full((30, 128, 3), 255, np.uint8)
        cv2.putText(text, label, (4, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

        columns.append(np.vstack([original, model_input, text]))
        columns.append(np.full((256 + 128 + 30, 6, 3), 255, np.uint8))      # white gap between columns

    cv2.imshow("check_crops", np.hstack(columns))
    if cv2.waitKey(0) == ord("q"):                                         # q = quit, any other key = new images
        break

cv2.destroyAllWindows()