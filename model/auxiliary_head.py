import torch.nn as nn


class AuxiliaryRegressionHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=None):
        super().__init__()

        hidden_dim = hidden_dim or input_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.mlp(x)
