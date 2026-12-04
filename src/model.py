from torch import nn
from torchvision import models

from src.constants import NUMBERS, TEAMS


class PlayerClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)   # pretrained ImageNet
        self.backbone.maxpool = nn.Identity()   # small input: drop one downsampling layer to keep digit detail
        self.backbone.fc = nn.Identity()        # drop the 1000-class layer -> backbone outputs 512 features
        self.team_head = nn.Linear(512, len(TEAMS))       # head 1: team
        self.number_head = nn.Linear(512, len(NUMBERS))   # head 2: jersey number

    def forward(self, x):
        features = self.backbone(x)
        return self.team_head(features), self.number_head(features)