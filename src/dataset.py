import csv

import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

from src.constants import (CLS_IMG_SIZE, CROPS_DIR, IMAGENET_MEAN, IMAGENET_STD, NO_NUMBER, NUMBERS, TEAMS,
                           TORSO_BOTTOM, TORSO_TOP)


def crop_torso(image):
    """Keep only the torso (where the number and shirt color are): drop head, legs, shoes -> harder to memorize individual players."""
    w, h = image.size
    return image.crop((0, int(h * TORSO_TOP), w, int(h * TORSO_BOTTOM)))


normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)   # same as ImageNet images

# TRAINING: light random augmentation so the model does not memorize
train_transform = T.Compose([
    T.Lambda(crop_torso),
    T.Resize((CLS_IMG_SIZE, CLS_IMG_SIZE)),
    T.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.9, 1.1)),   # small rotate / shift / zoom
    T.ColorJitter(brightness=0.3, contrast=0.3),                           # brightness / contrast (sun, shade)
    T.ToTensor(),
    normalize,
])

# EVALUATION and VIDEO: no random transforms
test_transform = T.Compose([
    T.Lambda(crop_torso),
    T.Resize((CLS_IMG_SIZE, CLS_IMG_SIZE)),
    T.ToTensor(),
    normalize,
])


class PlayerDataset(Dataset):
    def __init__(self, split, train):
        self.folder = CROPS_DIR / split
        self.transform = train_transform if train else test_transform
        with open(self.folder / "labels.csv", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        image = self.transform(Image.open(self.folder / row["file"]).convert("RGB"))
        team = TEAMS.index(row["team"])
        # learn the number only where it is CLEARLY visible; partially_visible (half digits) adds noise
        number = NUMBERS.index(row["number"]) if row["number_visible"] == "visible" else NO_NUMBER
        return image, team, number