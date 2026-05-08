import torch.nn as nn
import torchvision.models as models


class ImageEncoder(nn.Module):
    def __init__(self, output_dim=256):
        super().__init__()

        backbone = models.resnet18(pretrained=True)

        self.feature_extractor = nn.Sequential(
            *list(backbone.children())[:-1]   # 去掉fc
        )

        self.proj = nn.Linear(512, output_dim)

    def forward(self, x):
        feat = self.feature_extractor(x)  # [B, 512, 1, 1]
        feat = feat.view(feat.size(0), -1)
        return self.proj(feat)