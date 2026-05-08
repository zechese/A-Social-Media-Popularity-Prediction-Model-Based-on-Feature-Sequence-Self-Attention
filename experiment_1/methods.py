import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FROZEN_FEATURE_DIR = PROJECT_ROOT / "features" / "ablation_frozen"
OUTPUT_DIR = PROJECT_ROOT / "checkpoints" / "experiment_1" / "representative_methods"
MODEL_DIR = OUTPUT_DIR / "models"
PRED_DIR = OUTPUT_DIR / "predictions"
TRAIN_RESULTS_PATH = OUTPUT_DIR / "train_results.json"
TEST_RESULTS_PATH = OUTPUT_DIR / "comparison_results.json"
TEST_RESULTS_CSV = OUTPUT_DIR / "comparison_results.csv"
SUMMARY_JSON = OUTPUT_DIR / "comparison_summary.json"
SUMMARY_CSV = OUTPUT_DIR / "comparison_summary.csv"
PAPER_TABLE_CSV = OUTPUT_DIR / "paper_table.csv"
PAPER_TABLE_MD = OUTPUT_DIR / "paper_table.md"


METHOD_REGISTRY = {
    "ding2019_dnn": {
        "family": "paper_reimplementation",
        "representative_role": "multiple_feature_fusion_dnn_baseline",
        "input": "frozen_text_image_numeric_features",
        "loss": "mse_l2",
    },
    "lin2022_mmsa": {
        "family": "paper_reimplementation",
        "representative_role": "semantic_attention_with_image_proxy_baseline",
        "input": "same_frozen_text_image_as_semantic_numeric_features",
        "loss": "smooth_l1_l2",
    },
    "xu2020_modal_attention": {
        "family": "paper_reimplementation",
        "representative_role": "shared_dense_modality_attention_baseline",
        "input": "same_frozen_text_image_numeric_features",
        "loss": "smooth_l1_l2",
    },
    "hyfea_catboost": {
        "family": "paper_reimplementation",
        "representative_role": "hybrid_feature_catboost_baseline",
        "input": "adapted_hybrid_features_from_same_frozen_sources",
        "loss": "catboost_rmse_with_mae_eval",
    },
    "proposed_model": {
        "family": "proposed_model",
        "representative_role": "feature_sequence_self_attention_baseline",
        "input": "same_frozen_feature_sequence_inputs",
        "loss": "smooth_l1_l2",
    },
}

DEFAULT_METHODS = list(METHOD_REGISTRY)
ALL_METHODS = list(METHOD_REGISTRY)


class ModelConfig:
    hidden_dim = 256
    text_feature_dim = 768
    image_feature_dim = 512
    device = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def save_csv_with_fallback(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_csv(path, index=False)
        return path
    except PermissionError:
        fallback = path.with_name(f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}{path.suffix}")
        df.to_csv(fallback, index=False)
        print(f"CSV file is locked, saved fallback: {fallback}", flush=True)
        return fallback


def compute_metrics(y_true, pred):
    mse = float(mean_squared_error(y_true, pred))
    return {
        "mae": float(mean_absolute_error(y_true, pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, pred)),
    }


class FrozenFeatureDataset(Dataset):
    def __init__(self, split, max_samples=None):
        path = FROZEN_FEATURE_DIR / f"{split}.pt"
        if not path.exists():
            raise FileNotFoundError(
                f"Frozen feature file not found: {path}. "
                "Run experiment_2/extract_frozen_features.py first."
            )
        payload = torch.load(path, map_location="cpu")
        size = payload["label"].shape[0]
        if max_samples is not None:
            size = min(size, max_samples)
        self.text = payload["text"][:size].float()
        self.image = payload["image"][:size].float()
        self.num = payload["num"][:size].float()
        self.label = payload["label"][:size].float()

    def __len__(self):
        return self.label.shape[0]

    def __getitem__(self, idx):
        return {
            "text": self.text[idx],
            "image": self.image[idx],
            "num": self.num[idx],
            "label": self.label[idx],
        }


def build_frozen_loader(split, batch_size, shuffle=False, max_samples=None):
    dataset = FrozenFeatureDataset(split, max_samples=max_samples)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle), len(dataset)


def move_batch_to_device(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def load_frozen_payload(split, max_samples=None):
    path = FROZEN_FEATURE_DIR / f"{split}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Frozen feature file not found: {path}. "
            "Run experiment_2/extract_frozen_features.py first."
        )
    payload = torch.load(path, map_location="cpu")
    size = payload["label"].shape[0]
    if max_samples is not None:
        size = min(size, max_samples)
    return {
        "text": payload["text"][:size].float(),
        "image": payload["image"][:size].float(),
        "num": payload["num"][:size].float(),
        "label": payload["label"][:size].float(),
    }


def load_hyfea_features(split, max_samples=None):
    payload = load_frozen_payload(split, max_samples=max_samples)
    text = payload["text"]
    image = payload["image"]
    num = payload["num"]

    text_mean = text.mean(dim=1)
    text_item_norms = torch.linalg.vector_norm(text, dim=2)
    image_norm = torch.linalg.vector_norm(image, dim=1, keepdim=True)
    num_mean = num.mean(dim=1, keepdim=True)
    num_std = num.std(dim=1, unbiased=False, keepdim=True)
    engineered = torch.cat([text_item_norms, image_norm, num_mean, num_std], dim=1)
    features = torch.cat([num, text_mean, image, engineered], dim=1)
    labels = payload["label"].reshape(-1)
    return features.numpy().astype(np.float32, copy=False), labels.numpy().astype(np.float32, copy=False)


def catboost_gpu_available(args):
    if not getattr(args, "use_gpu", True):
        return False
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return False
    try:
        result = subprocess.run(
            [nvidia_smi, "-L"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and "GPU" in result.stdout


def build_hyfea_catboost(args, force_cpu=False):
    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:
        raise ImportError("catboost is not installed. Install catboost before running hyfea_catboost.") from exc

    params = {
        "loss_function": "RMSE",
        "eval_metric": "MAE",
        "iterations": args.hyfea_iterations,
        "learning_rate": args.hyfea_learning_rate,
        "depth": args.hyfea_depth,
        "l2_leaf_reg": args.hyfea_l2_leaf_reg,
        "random_seed": args.seed,
        "od_type": "Iter",
        "od_wait": args.hyfea_early_stopping_rounds,
        "allow_writing_files": True,
        "train_dir": str(OUTPUT_DIR / "hyfea_catboost_train_info"),
        "verbose": args.hyfea_verbose,
    }
    if force_cpu:
        params["task_type"] = "CPU"
    elif args.hyfea_task_type:
        params["task_type"] = args.hyfea_task_type
    elif catboost_gpu_available(args):
        params["task_type"] = "GPU"
    return CatBoostRegressor(**params)


def save_hyfea_catboost(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path))


def load_hyfea_catboost(path):
    from catboost import CatBoostRegressor

    model = CatBoostRegressor()
    model.load_model(str(path))
    return model


class SafeBatchNorm1d(nn.BatchNorm1d):
    def forward(self, x):
        if self.training and x.shape[0] == 1:
            return F.batch_norm(
                x,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=False,
                momentum=0.0,
                eps=self.eps,
            )
        return super().forward(x)


class DenseBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm = SafeBatchNorm1d(out_dim)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.norm(self.linear(x)))


class Ding2019DNN(nn.Module):
    def __init__(self, text_dim=768, image_dim=512, num_dim=6):
        super().__init__()
        input_dim = image_dim + text_dim + num_dim
        dims = [input_dim, 256, 128, 128, 128]
        self.blocks = nn.Sequential(
            DenseBlock(dims[0], dims[1]),
            DenseBlock(dims[1], dims[2]),
            DenseBlock(dims[2], dims[3]),
            DenseBlock(dims[3], dims[4]),
        )
        self.output = nn.Linear(dims[-1], 1)

    def forward(self, batch):
        text = batch["text"].mean(dim=1)
        x = torch.cat([batch["image"], text, batch["num"]], dim=1)
        return {"main_pred": self.output(self.blocks(x))}


class AdditiveAttentionPooling(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Tanh(),
            nn.Linear(dim, 1),
        )

    def forward(self, x):
        weights = torch.softmax(self.scorer(x), dim=1)
        pooled = torch.sum(weights * x, dim=1)
        return pooled, weights


class Lin2022MMSA(nn.Module):
    def __init__(self, hidden_dim=256, text_items=5, text_dim=768, image_dim=512, num_dim=6):
        super().__init__()
        self.text_item_encoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(text_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                )
                for _ in range(text_items)
            ]
        )
        self.semantic_attention = AdditiveAttentionPooling(hidden_dim)
        self.image_semantic_encoder = nn.Sequential(
            nn.Linear(image_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.register_buffer("num_mean", torch.zeros(num_dim))
        self.register_buffer("num_std", torch.ones(num_dim))
        self.num_encoder = nn.Sequential(
            nn.Linear(num_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def set_numeric_stats(self, mean, std):
        std = torch.clamp(std, min=1e-6)
        self.num_mean.copy_(mean.detach().cpu())
        self.num_std.copy_(std.detach().cpu())

    def encode_semantic(self, text, image):
        encoded = []
        for idx, encoder in enumerate(self.text_item_encoders):
            encoded.append(encoder(text[:, idx, :]))
        encoded.append(self.image_semantic_encoder(image))
        semantic_items = torch.stack(encoded, dim=1)
        z_semantic, semantic_attention = self.semantic_attention(semantic_items)
        return z_semantic, semantic_attention

    def forward(self, batch):
        z_semantic, semantic_attention = self.encode_semantic(batch["text"], batch["image"])
        num = (batch["num"] - self.num_mean) / self.num_std
        z_num = self.num_encoder(num)
        fused = torch.cat([z_semantic, z_num], dim=1)
        return {
            "main_pred": self.regressor(fused),
            "semantic_attention": semantic_attention,
        }


class ModalityAttentionFusion(nn.Module):
    def __init__(self, hidden_dim=256, num_modalities=3):
        super().__init__()
        self.num_modalities = num_modalities
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, modality_stack, shared_context):
        context = shared_context.unsqueeze(1).expand(-1, self.num_modalities, -1)
        scores = self.scorer(torch.cat([modality_stack, context], dim=-1))
        weights = torch.softmax(scores, dim=1)
        fused = torch.sum(weights * modality_stack, dim=1)
        return fused, weights


class Xu2020ModalAttention(nn.Module):
    def __init__(self, hidden_dim=256, text_dim=768, image_dim=512, num_dim=6):
        super().__init__()
        self.text_encoder = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.image_encoder = nn.Sequential(
            nn.Linear(image_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.register_buffer("num_mean", torch.zeros(num_dim))
        self.register_buffer("num_std", torch.ones(num_dim))
        self.num_encoder = nn.Sequential(
            nn.Linear(num_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.shared_dense = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.modality_attention = ModalityAttentionFusion(hidden_dim, num_modalities=3)
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def set_numeric_stats(self, mean, std):
        std = torch.clamp(std, min=1e-6)
        self.num_mean.copy_(mean.detach().cpu())
        self.num_std.copy_(std.detach().cpu())

    def forward(self, batch):
        z_text = self.text_encoder(batch["text"].mean(dim=1))
        z_img = self.image_encoder(batch["image"])
        num = (batch["num"] - self.num_mean) / self.num_std
        z_num = self.num_encoder(num)
        modality_stack = torch.stack([z_text, z_img, z_num], dim=1)
        shared_context = self.shared_dense(torch.cat([z_text, z_img, z_num], dim=1))
        weighted_fusion, modality_attention = self.modality_attention(modality_stack, shared_context)
        fused = torch.cat([shared_context, weighted_fusion], dim=1)
        return {
            "main_pred": self.regressor(fused),
            "modality_attention": modality_attention,
        }


def build_representative_model(name, args):
    config = ModelConfig()
    config.hidden_dim = args.hidden_dim
    config.device = "cuda" if args.use_gpu and torch.cuda.is_available() else "cpu"

    if name == "ding2019_dnn":
        return Ding2019DNN(
            text_dim=config.text_feature_dim,
            image_dim=config.image_feature_dim,
            num_dim=6,
        )
    if name == "lin2022_mmsa":
        return Lin2022MMSA(
            hidden_dim=config.hidden_dim,
            text_dim=config.text_feature_dim,
            image_dim=config.image_feature_dim,
            num_dim=6,
        )
    if name == "xu2020_modal_attention":
        return Xu2020ModalAttention(
            hidden_dim=config.hidden_dim,
            text_dim=config.text_feature_dim,
            image_dim=config.image_feature_dim,
            num_dim=6,
        )
    if name == "proposed_model":
        from experiment_2.sequence_ablation_model import FeatureSequenceAblationModel

        return FeatureSequenceAblationModel(config, "full")

    raise ValueError(f"Unknown representative method: {name}")


def method_metadata(name):
    if name not in METHOD_REGISTRY:
        raise ValueError(f"Unknown representative method: {name}")
    return METHOD_REGISTRY[name]
