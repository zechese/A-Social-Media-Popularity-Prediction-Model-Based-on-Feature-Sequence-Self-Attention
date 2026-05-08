import os
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as models
from transformers import BertModel

from .predictor import Predictor


def resolve_pretrained_path(model_name):
    model_path = Path(str(model_name))
    if model_path.exists():
        return str(model_path)

    cache_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    repo_dir = cache_root / "hub" / f"models--{str(model_name).replace('/', '--')}"
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.exists():
        return model_name

    snapshots = sorted(
        [p for p in snapshots_dir.iterdir() if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for snapshot in snapshots:
        if (snapshot / "config.json").exists():
            return str(snapshot)
    return str(snapshots[0]) if snapshots else model_name


class ScalarFieldEncoder(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x):
        return self.net(x)


class FieldTokenSelfAttentionFusion(nn.Module):
    def __init__(self, dim=256, num_tokens=12):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.fuse_proj = nn.Linear(dim * num_tokens, dim)
        self.scale = dim ** -0.5

    def forward(self, tokens):
        q = self.q_proj(tokens)
        k = self.k_proj(tokens)
        v = self.v_proj(tokens)
        attn_scores = torch.matmul(q, k.transpose(1, 2)) * self.scale
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        enhanced = tokens + self.out_proj(attn_output)
        return self.fuse_proj(enhanced.flatten(start_dim=1))


class FullModel(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.dim = config.hidden_dim
        self.fields = ["title", "tags", "description", "category", "user_id"]
        self.numeric_field_count = 6

        bert_name = resolve_pretrained_path(config.bert_name)
        self.bert = BertModel.from_pretrained(bert_name, local_files_only=True)
        bert_dim = self.bert.config.hidden_size

        self.text_field_projs = nn.ModuleList(
            [nn.Linear(bert_dim, self.dim) for _ in self.fields]
        )

        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.image_feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
        self.image_proj = nn.Linear(512, self.dim)

        self.num_field_encoders = nn.ModuleList(
            [ScalarFieldEncoder(self.dim) for _ in range(self.numeric_field_count)]
        )

        self.token_norms = nn.ModuleList(
            [nn.LayerNorm(self.dim) for _ in range(len(self.fields) + 1 + self.numeric_field_count)]
        )
        self.fusion = FieldTokenSelfAttentionFusion(
            dim=self.dim,
            num_tokens=len(self.fields) + 1 + self.numeric_field_count,
        )
        self.predictor = Predictor(self.dim)

    def encode_text_field(self, input_ids, attention_mask, proj):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = outputs.last_hidden_state[:, 0]
        return proj(cls_embedding)

    def encode_image(self, image):
        feat = self.image_feature_extractor(image)
        feat = feat.view(feat.size(0), -1)
        return self.image_proj(feat)

    def forward(self, batch):
        tokens = []

        for idx, field in enumerate(self.fields):
            input_ids, attention_mask = batch["text"][field]
            tokens.append(
                self.encode_text_field(
                    input_ids,
                    attention_mask,
                    self.text_field_projs[idx],
                )
            )

        tokens.append(self.encode_image(batch["image"]))

        for idx, encoder in enumerate(self.num_field_encoders):
            numeric_field = batch["num"][:, idx : idx + 1]
            tokens.append(encoder(numeric_field))

        tokens = [norm(token) for norm, token in zip(self.token_norms, tokens)]
        token_sequence = torch.stack(tokens, dim=1)
        fused = self.fusion(token_sequence)

        return {
            "main_pred": self.predictor(fused),
        }
