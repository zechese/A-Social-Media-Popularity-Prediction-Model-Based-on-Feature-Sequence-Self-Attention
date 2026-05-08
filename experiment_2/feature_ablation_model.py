import torch
import torch.nn as nn

from model.num_encoder import NumEncoder
from model.fusion import Fusion
from model.predictor import Predictor
from model.auxiliary_head import AuxiliaryRegressionHead


class TextFeatureEncoder(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=256, use_field_attention=True):
        super().__init__()

        self.use_field_attention = use_field_attention
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        x = self.proj(x)
        if not self.use_field_attention:
            return x.mean(dim=1)

        scores = self.attn(x)
        weights = torch.softmax(scores, dim=1)
        return (x * weights).sum(dim=1)


class ImageFeatureEncoder(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256):
        super().__init__()

        self.proj = nn.Linear(input_dim, hidden_dim)

    def forward(self, x):
        return self.proj(x)


class FlexibleAttentionFusion(nn.Module):
    def __init__(self, dim=256):
        super().__init__()

        self.attn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, 1)
        )

    def forward(self, features):
        x = torch.stack(features, dim=1)
        scores = self.attn(x)
        weights = torch.softmax(scores, dim=1)
        return (x * weights).sum(dim=1)


class MeanFusion(nn.Module):
    def forward(self, features):
        return torch.stack(features, dim=1).mean(dim=1)


class ConcatFusion(nn.Module):
    def __init__(self, dim=256, num_modalities=3):
        super().__init__()
        self.proj = nn.Linear(dim * num_modalities, dim)

    def forward(self, features):
        return self.proj(torch.cat(features, dim=1))


class FeatureAblationModel(nn.Module):
    def __init__(self, config, ablation_type="full"):
        super().__init__()

        valid_types = {
            "full",
            "no_text",
            "no_image",
            "no_num",
            "no_attention",
            "no_aux_heads",
            "only_num"
        }
        if ablation_type not in valid_types:
            raise ValueError(f"Unsupported ablation_type: {ablation_type}")

        self.ablation_type = ablation_type
        self.dim = config.hidden_dim
        self.use_text = ablation_type not in {"no_text", "only_num"}
        self.use_image = ablation_type not in {"no_image", "only_num"}
        self.use_num = ablation_type != "no_num"
        self.use_attention = ablation_type != "no_attention"
        self.use_field_attention = True
        self.use_aux_heads = ablation_type != "no_aux_heads"

        if self.use_text:
            self.text_encoder = TextFeatureEncoder(
                config.text_feature_dim,
                self.dim,
                use_field_attention=self.use_field_attention,
            )
            if self.use_aux_heads:
                self.text_aux_head = AuxiliaryRegressionHead(self.dim)

        if self.use_image:
            self.image_encoder = ImageFeatureEncoder(config.image_feature_dim, self.dim)
            if self.use_aux_heads:
                self.image_aux_head = AuxiliaryRegressionHead(self.dim)

        if self.use_num:
            self.num_encoder = NumEncoder(6, self.dim)
            if self.use_aux_heads:
                self.num_aux_head = AuxiliaryRegressionHead(self.dim)

        active_modalities = sum([self.use_text, self.use_image, self.use_num])
        if active_modalities == 1:
            self.fusion = MeanFusion()
        elif self.use_attention and self.use_text and self.use_image and self.use_num:
            self.fusion = Fusion(self.dim)
        elif self.use_attention:
            self.fusion = FlexibleAttentionFusion(self.dim)
        else:
            self.fusion = ConcatFusion(self.dim, active_modalities)

        self.predictor = Predictor(self.dim)

    def forward(self, batch):
        features = []
        outputs = {}

        if self.use_text:
            text_feat = self.text_encoder(batch["text"])
            features.append(text_feat)
            if self.use_aux_heads:
                outputs["text_pred"] = self.text_aux_head(text_feat)

        if self.use_image:
            image_feat = self.image_encoder(batch["image"])
            features.append(image_feat)
            if self.use_aux_heads:
                outputs["image_pred"] = self.image_aux_head(image_feat)

        if self.use_num:
            num_feat = self.num_encoder(batch["num"])
            features.append(num_feat)
            if self.use_aux_heads:
                outputs["num_pred"] = self.num_aux_head(num_feat)

        if isinstance(self.fusion, Fusion):
            fused = self.fusion(text_feat, image_feat, num_feat)
        else:
            fused = self.fusion(features)

        outputs["main_pred"] = self.predictor(fused)
        return outputs
