import random

import cv2
import numpy as np

from src.constants import (CHECK_CROPS_SAMPLES, CHECK_CROPS_SPLIT, CHECK_CROPS_TRAIN_MODE, CROPS_DIR, IMAGENET_MEAN,
                           IMAGENET_STD, TEAMS, TORSO_BOTTOM, TORSO_TOP)
from src.dataset import PlayerDataset, number_to_text

RED = (0, 0, 255)            # OpenCV colours are (blue, green, red)
BLACK = (0, 0, 0)
WHITE_PIXEL = 255

dataset = PlayerDataset(CHECK_CROPS_SPLIT, train=CHECK_CROPS_TRAIN_MODE)


def tensor_to_image(x):
    """Model input tensor (3, H, W) -> OpenCV image, to display it."""
    image = x.numpy()
    image = image.transpose(1, 2, 0)                                       # (3, H, W) -> (H, W, 3)
    image = image * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)      # undo Normalize
    image = image.clip(0, 1) * 255                                         # undo ToTensor (0..1 -> 0..255)
    image = image.astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


while True:
    columns = []
    sample_indices = random.sample(range(len(dataset)), CHECK_CROPS_SAMPLES)
    for i in sample_indices:
        # Top: the crop saved by 02, red box = torso band that is kept
        crop_path = CROPS_DIR / CHECK_CROPS_SPLIT / dataset.rows[i]["file"]
        crop = cv2.imread(str(crop_path))
        h, w = crop.shape[:2]
        torso_top = int(h * TORSO_TOP)
        torso_bottom = int(h * TORSO_BOTTOM)
        cv2.rectangle(crop, (0, torso_top), (w - 1, torso_bottom), RED, 1)
        crop = cv2.resize(crop, (128, 256))

        # Middle: the image the model REALLY gets (torso, 64x64, augmentation in train mode)
        x, team_index, number_index = dataset[i]
        model_input = tensor_to_image(x)
        model_input = cv2.resize(model_input, (128, 128), interpolation=cv2.INTER_NEAREST)

        # Bottom: the label the model is taught ("#-" = image not used to learn the number)
        label = f"{TEAMS[team_index]} #{number_to_text(number_index)}"
        text_area = np.full((30, 128, 3), WHITE_PIXEL, np.uint8)
        cv2.putText(text_area, label, (4, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, BLACK, 1)

        column = np.vstack([crop, model_input, text_area])
        gap = np.full((column.shape[0], 6, 3), WHITE_PIXEL, np.uint8)       # white gap between columns
        columns.append(column)
        columns.append(gap)

    cv2.imshow("check_crops", np.hstack(columns))
    key = cv2.waitKey(0)     # q = quit, any other key = new images
    if key == ord("q"):
        break

cv2.destroyAllWindows()
