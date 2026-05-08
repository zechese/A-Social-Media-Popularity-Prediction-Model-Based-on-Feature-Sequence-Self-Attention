import torch.nn as nn


class Predictor(nn.Module):
    def __init__(self, dim=256):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, 1)
        )

    def forward(self, x):
        return self.mlp(x)