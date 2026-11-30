"""RGB classifier for 28 by 28 medical images."""

from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.AvgPool2d(3, 3),
        )
        self.head = nn.Linear(512, classes)

    def forward(self, x):
        return self.head(self.features(x).flatten(1))
