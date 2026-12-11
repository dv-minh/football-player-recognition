import csv

import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

from src.constants import (CLS_IMG_SIZE, CROPS_DIR, IMAGENET_MEAN, IMAGENET_STD, NO_NUMBER, NUMBERS, TEAMS,
                           TORSO_BOTTOM, TORSO_TOP)


def crop_torso(image):
    """Keep only the torso (shirt colour + number). Dropping head, legs and shoes makes players harder to memorise."""
    w, h = image.size
    top = int(h * TORSO_TOP)
    bottom = int(h * TORSO_BOTTOM)
    return image.crop((0, top, w, bottom))


def number_to_text(number_index):
    """Number class index -> jersey number as text. NO_NUMBER -> '-'"""
    if number_index == NO_NUMBER:
        return "-"
    return NUMBERS[number_index]


normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)   # the pretrained ResNet expects this

# TRAINING: light random changes so the model does not memorise single images
train_transform = T.Compose([
    T.Lambda(crop_torso),
    T.Resize((CLS_IMG_SIZE, CLS_IMG_SIZE)),
    T.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.9, 1.1)),   # small rotate / shift / zoom
    T.ColorJitter(brightness=0.3, contrast=0.3),                           # sun / shade
    T.ToTensor(),
    normalize,
])

# EVALUATION and VIDEO: no random changes, same result every time
test_transform = T.Compose([
    T.Lambda(crop_torso),
    T.Resize((CLS_IMG_SIZE, CLS_IMG_SIZE)),
    T.ToTensor(),
    normalize,
])


class PlayerDataset(Dataset):
    """Player crops of one split. Item = (image tensor, team index, number index or NO_NUMBER)."""

    def __init__(self, split, train):
        self.folder = CROPS_DIR / split
        if train:
            self.transform = train_transform
        else:
            self.transform = test_transform
        with open(self.folder / "labels.csv", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        image = Image.open(self.folder / row["file"]).convert("RGB")
        image_tensor = self.transform(image)
        team_index = TEAMS.index(row["team"])

        # Learn the number only where it is clearly visible: half-visible digits teach wrong labels
        if row["number_visible"] == "visible":
            number_index = NUMBERS.index(row["number"])
        else:
            number_index = NO_NUMBER
        return image_tensor, team_index, number_index
