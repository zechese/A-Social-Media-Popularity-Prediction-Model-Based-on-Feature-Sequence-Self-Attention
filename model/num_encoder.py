import torch.nn as nn


class NumEncoder(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=256):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x):
        return self.mlp(x)