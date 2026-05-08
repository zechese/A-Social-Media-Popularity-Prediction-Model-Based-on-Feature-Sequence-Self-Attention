import torch
import torch.nn as nn


class TextSequenceEncoder(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=256, num_items=5):
        super().__init__()
        self.projs = nn.ModuleList([nn.Linear(input_dim, hidden_dim) for _ in range(num_items)])

    def forward(self, x):
        return [proj(x[:, idx, :]) for idx, proj in enumerate(self.projs)]


class ImageSequenceEncoder(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256):
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)

    def forward(self, x):
        return self.proj(x)


class ScalarSequenceEncoder(nn.Module):
    def __init__(self, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x):
        return self.net(x)


class Predictor(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, 1),
        )

    def forward(self, x):
        return self.mlp(x)


class SequenceAttentionFusion(nn.Module):
    def __init__(self, dim=256, max_tokens=12, use_residual=True):
        super().__init__()
        self.use_residual = use_residual
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.concat_proj = nn.Linear(dim * max_tokens, dim)
        self.scale = dim ** -0.5

    def forward(self, tokens, positions, return_attention=False):
        q = self.q_proj(tokens)
        k = self.k_proj(tokens)
        v = self.v_proj(tokens)
        scores = torch.matmul(q, k.transpose(1, 2)) * self.scale
        weights = torch.softmax(scores, dim=-1)
        attn_output = torch.matmul(weights, v)
        attn_output = self.out_proj(attn_output)
        enhanced = tokens + attn_output if self.use_residual else attn_output

        padded = tokens.new_zeros(tokens.size(0), 12, tokens.size(-1))
        padded[:, positions, :] = enhanced
        fused = self.concat_proj(padded.flatten(start_dim=1))
        if return_attention:
            return fused, weights
        return fused


class SequenceConcatFusion(nn.Module):
    def __init__(self, dim=256, max_tokens=12):
        super().__init__()
        self.concat_proj = nn.Linear(dim * max_tokens, dim)

    def forward(self, tokens, positions):
        padded = tokens.new_zeros(tokens.size(0), 12, tokens.size(-1))
        padded[:, positions, :] = tokens
        return self.concat_proj(padded.flatten(start_dim=1))


class FeatureSequenceAblationModel(nn.Module):
    VALID_TYPES = {
        "full",
        "no_text",
        "no_image",
        "no_num",
        "no_self_attention",
        "no_sequence_split",
        "no_residual",
        "no_layernorm",
    }

    TEXT_POSITIONS = [0, 1, 2, 3, 4]
    IMAGE_POSITION = 5
    NUM_POSITIONS = [6, 7, 8, 9, 10, 11]

    def __init__(self, config, ablation_type="full"):
        super().__init__()

        if ablation_type not in self.VALID_TYPES:
            raise ValueError(f"Unsupported ablation_type: {ablation_type}")

        self.ablation_type = ablation_type
        self.dim = config.hidden_dim
        self.use_text = ablation_type != "no_text"
        self.use_image = ablation_type != "no_image"
        self.use_num = ablation_type != "no_num"
        self.use_self_attention = ablation_type != "no_self_attention"
        self.use_sequence_split = ablation_type != "no_sequence_split"
        self.use_residual = ablation_type != "no_residual"
        self.use_layernorm = ablation_type != "no_layernorm"

        self.text_encoder = TextSequenceEncoder(config.text_feature_dim, self.dim, num_items=5)
        self.image_encoder = ImageSequenceEncoder(config.image_feature_dim, self.dim)
        self.num_encoders = nn.ModuleList([ScalarSequenceEncoder(self.dim) for _ in range(6)])
        self.token_norms = nn.ModuleList([nn.LayerNorm(self.dim) for _ in range(12)])

        if self.use_self_attention:
            self.fusion = SequenceAttentionFusion(
                dim=self.dim,
                max_tokens=12,
                use_residual=self.use_residual,
            )
        else:
            self.fusion = SequenceConcatFusion(dim=self.dim, max_tokens=12)

        self.predictor = Predictor(self.dim)

    def _apply_norm(self, token, position):
        if not self.use_layernorm:
            return token
        return self.token_norms[position](token)

    def _build_split_sequence(self, batch):
        tokens = []
        positions = []

        if self.use_text:
            text_tokens = self.text_encoder(batch["text"])
            for pos, token in zip(self.TEXT_POSITIONS, text_tokens):
                tokens.append(self._apply_norm(token, pos))
                positions.append(pos)

        if self.use_image:
            image_token = self.image_encoder(batch["image"])
            tokens.append(self._apply_norm(image_token, self.IMAGE_POSITION))
            positions.append(self.IMAGE_POSITION)

        if self.use_num:
            for pos, encoder in zip(self.NUM_POSITIONS, self.num_encoders):
                token = encoder(batch["num"][:, pos - self.NUM_POSITIONS[0] : pos - self.NUM_POSITIONS[0] + 1])
                tokens.append(self._apply_norm(token, pos))
                positions.append(pos)

        return tokens, positions

    def _build_coarse_sequence(self, batch):
        tokens = []
        positions = []

        if self.use_text:
            text_tokens = self.text_encoder(batch["text"])
            text_token = torch.stack(text_tokens, dim=1).mean(dim=1)
            tokens.append(self._apply_norm(text_token, self.TEXT_POSITIONS[0]))
            positions.append(self.TEXT_POSITIONS[0])

        if self.use_image:
            image_token = self.image_encoder(batch["image"])
            tokens.append(self._apply_norm(image_token, self.IMAGE_POSITION))
            positions.append(self.IMAGE_POSITION)

        if self.use_num:
            numeric_tokens = []
            for idx, encoder in enumerate(self.num_encoders):
                numeric_tokens.append(encoder(batch["num"][:, idx : idx + 1]))
            num_token = torch.stack(numeric_tokens, dim=1).mean(dim=1)
            tokens.append(self._apply_norm(num_token, self.NUM_POSITIONS[0]))
            positions.append(self.NUM_POSITIONS[0])

        return tokens, positions

    def forward(self, batch, return_attention=False):
        if self.use_sequence_split:
            tokens, positions = self._build_split_sequence(batch)
        else:
            tokens, positions = self._build_coarse_sequence(batch)

        if not tokens:
            raise ValueError("No active sequence items remain for the current ablation setting.")

        token_tensor = torch.stack(tokens, dim=1)
        outputs = {}
        if self.use_self_attention and return_attention:
            fused, attention_weights = self.fusion(token_tensor, positions, return_attention=True)
            outputs["attention_weights"] = attention_weights
            outputs["attention_positions"] = positions
        else:
            fused = self.fusion(token_tensor, positions)
        outputs["main_pred"] = self.predictor(fused)
        return outputs
