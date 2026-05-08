import json
import os
import sys
from pathlib import Path

import math
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiment_2.sequence_ablation_model import FeatureSequenceAblationModel
from experiment_2.feature_dataset import FrozenFeatureDataset
from utils import RunLogger


class Config:
    project_root = PROJECT_ROOT
    feature_dir = project_root / "features" / "ablation_frozen"
    val_features = str(feature_dir / "val.pt")
    test_features = str(feature_dir / "test.pt")

    checkpoint_dir = str(project_root / "checkpoints" / "ablation")
    train_results_path = str(project_root / "checkpoints" / "ablation" / "ablation_train_results.json")
    results_path = str(project_root / "checkpoints" / "ablation" / "ablation_results.json")
    log_dir = str(project_root / "logs")

    batch_size = 128
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hidden_dim = 256
    text_feature_dim = 768
    image_feature_dim = 512


def move_batch_to_device(batch, device):
    for key in batch:
        batch[key] = batch[key].to(device)
    return batch


def mse(pred, target):
    return torch.mean((pred - target) ** 2)


def mae(pred, target):
    return torch.mean(torch.abs(pred - target))


def build_loader(feature_path, batch_size):
    dataset = FrozenFeatureDataset(feature_path)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    return loader, len(dataset), dataset.metadata


def evaluate(model, loader, device):
    model.eval()
    criterion = torch.nn.SmoothL1Loss()
    total_loss = 0
    preds = []
    labels = []

    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(batch)
            pred = outputs["main_pred"]
            label = batch["label"]
            total_loss += criterion(pred, label).item()
            preds.append(pred.detach().cpu())
            labels.append(label.detach().cpu())

    preds = torch.cat(preds, dim=0)
    labels = torch.cat(labels, dim=0)
    mse_value = mse(preds, labels).item()
    mae_value = mae(preds, labels).item()
    rmse_value = math.sqrt(mse_value)
    sse = torch.sum((preds - labels) ** 2)
    label_mean = torch.mean(labels)
    sst = torch.sum((labels - label_mean) ** 2)
    if torch.isclose(sst, torch.tensor(0.0, dtype=sst.dtype)):
        r2_value = 0.0
    else:
        r2_value = (1.0 - sse / sst).item()

    return {
        "loss": total_loss / len(loader),
        "mse": mse_value,
        "mae": mae_value,
        "rmse": rmse_value,
        "r2": r2_value,
    }


def load_train_results(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Training results not found: {path}\n"
            "Run experiment_2/train_ablation.py first."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_checkpoint_state(path, device):
    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    return checkpoint


def test_one_run(run, config, val_loader, test_loader, logger):
    ablation_type = run["ablation_type"]
    seed = run["seed"]
    checkpoint = run["checkpoint"]
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    model = FeatureSequenceAblationModel(config, ablation_type).to(config.device)
    model.load_state_dict(load_checkpoint_state(checkpoint, config.device))

    val_metrics = evaluate(model, val_loader, config.device)
    test_metrics = evaluate(model, test_loader, config.device)

    logger.log(
        f"{ablation_type} seed={seed}: "
        f"val_loss={val_metrics['loss']:.6f} "
        f"val_mse={val_metrics['mse']:.6f} "
        f"val_mae={val_metrics['mae']:.6f} "
        f"test_loss={test_metrics['loss']:.6f} "
        f"test_mse={test_metrics['mse']:.6f} "
        f"test_mae={test_metrics['mae']:.6f} "
        f"test_rmse={test_metrics['rmse']:.6f} "
        f"test_r2={test_metrics['r2']:.6f}"
    )

    return {
        "ablation_type": ablation_type,
        "seed": seed,
        "selection_metric": run.get("selection_metric", "val_mae"),
        "val_loss": val_metrics["loss"],
        "val_mse": val_metrics["mse"],
        "val_mae": val_metrics["mae"],
        "val_rmse": val_metrics["rmse"],
        "val_r2": val_metrics["r2"],
        "test_loss": test_metrics["loss"],
        "test_mse": test_metrics["mse"],
        "test_mae": test_metrics["mae"],
        "test_rmse": test_metrics["rmse"],
        "test_r2": test_metrics["r2"],
        "checkpoint": checkpoint,
        "feature_policy": "frozen_feature_sequence_inputs",
        "label_transform": "none_csv_label_already_log_transformed",
    }


def mean(values):
    return sum(values) / len(values)


def std(values):
    if len(values) <= 1:
        return 0.0
    avg = mean(values)
    variance = sum((value - avg) ** 2 for value in values) / (len(values) - 1)
    return variance ** 0.5


def summarize_runs(runs):
    summary = []
    ablation_types = []
    for run in runs:
        if run["ablation_type"] not in ablation_types:
            ablation_types.append(run["ablation_type"])

    metrics = [
        "val_loss",
        "val_mse",
        "val_mae",
        "val_rmse",
        "val_r2",
        "test_loss",
        "test_mse",
        "test_mae",
        "test_rmse",
        "test_r2",
    ]
    for ablation_type in ablation_types:
        grouped = [run for run in runs if run["ablation_type"] == ablation_type]
        item = {
            "ablation_type": ablation_type,
            "num_seeds": len(grouped),
            "seeds": [run["seed"] for run in grouped],
            "selection_metric": "val_mae",
            "checkpoints": [run["checkpoint"] for run in grouped],
        }
        for metric in metrics:
            values = [run[metric] for run in grouped]
            item[f"{metric}_mean"] = mean(values)
            item[f"{metric}_std"] = std(values)
        summary.append(item)
    return summary


def main():
    config = Config()
    logger = RunLogger(config.log_dir, "ablation_test")
    logger.log("===== Ablation Test With Saved Checkpoints =====")
    logger.log(f"Log file: {logger.path}")
    logger.log(f"Device: {config.device}")
    logger.log(f"Train results path: {config.train_results_path}")
    logger.log(f"Results path: {config.results_path}")

    train_payload = load_train_results(config.train_results_path)
    val_loader, val_size, metadata = build_loader(config.val_features, config.batch_size)
    test_loader, test_size, _ = build_loader(config.test_features, config.batch_size)
    logger.log(f"Samples: val={val_size}, test={test_size}")

    runs = [
        test_one_run(run, config, val_loader, test_loader, logger)
        for run in train_payload.get("runs", [])
    ]
    summary = summarize_runs(runs)

    payload = {
        "metadata": {
            **train_payload.get("metadata", {}),
            "test_feature_metadata": metadata,
            "source_train_results": config.train_results_path,
        },
        "runs": runs,
        "summary": summary,
    }
    with open(config.results_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    logger.log("Ablation test finished.")


if __name__ == "__main__":
    main()
