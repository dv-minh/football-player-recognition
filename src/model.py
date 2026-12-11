from torch import nn
from torchvision import models

from src.constants import NUMBERS, TEAMS


class PlayerClassifier(nn.Module):
    """ResNet18 backbone shared by two heads: team and jersey number."""

    def __init__(self):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)   # pretrained on ImageNet
        feature_size = backbone.fc.in_features    # 512 for ResNet18
        backbone.maxpool = nn.Identity()          # small input: skip one downsampling to keep digit detail
        backbone.fc = nn.Identity()               # drop the 1000-class layer: the backbone now outputs features
        self.backbone = backbone
        self.team_head = nn.Linear(feature_size, len(TEAMS))
        self.number_head = nn.Linear(feature_size, len(NUMBERS))

    def forward(self, x):
        features = self.backbone(x)
        team_logits = self.team_head(features)
        number_logits = self.number_head(features)
        return team_logits, number_logits
