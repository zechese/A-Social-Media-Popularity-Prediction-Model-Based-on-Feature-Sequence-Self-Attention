import torch
import torch.nn as nn


class Fusion(nn.Module):
    def __init__(self, dim=256):
        super().__init__()

        self.attn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, 1)
        )

    def forward(self, text, image, num):
        # [B, 3, D]
        x = torch.stack([text, image, num], dim=1)

        scores = self.attn(x)       # [B, 3, 1]
        weights = torch.softmax(scores, dim=1)

        out = (x * weights).sum(dim=1)  # [B, D]

        return out