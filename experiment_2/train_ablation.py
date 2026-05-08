import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiment_2.sequence_ablation_model import FeatureSequenceAblationModel
from experiment_2.feature_dataset import FrozenFeatureDataset
from utils import RunLogger, set_seed


class Config:
    project_root = PROJECT_ROOT
    feature_dir = project_root / "features" / "ablation_frozen"
    train_features = str(feature_dir / "train.pt")
    val_features = str(feature_dir / "val.pt")

    checkpoint_dir = str(project_root / "checkpoints" / "ablation")
    train_results_path = str(project_root / "checkpoints" / "ablation" / "ablation_train_results.json")
    log_dir = str(project_root / "logs")

    ablation_types = [
        "full",
        "no_text",
        "no_image",
        "no_num",
        "no_self_attention",
        "no_sequence_split",
        "no_residual",
        "no_layernorm",
    ]
    seeds = [42]

    batch_size = 128
    lr = 1e-4
    epochs = 100
    lambda_l2 = 1e-4


    device = "cuda" if torch.cuda.is_available() else "cpu"
    hidden_dim = 256
    text_feature_dim = 768
    image_feature_dim = 512


def parse_args():
    parser = argparse.ArgumentParser(description="Train feature-sequence ablation models.")
    parser.add_argument(
        "--ablation-types",
        nargs="+",
        choices=Config.ablation_types,
        default=None,
        help="Only train the specified ablation types.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Random seeds to run. Example: --seeds 42",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs.",
    )
    return parser.parse_args()


def move_batch_to_device(batch, device):
    for key in batch:
        batch[key] = batch[key].to(device)
    return batch


def mse(pred, target):
    return torch.mean((pred - target) ** 2)


def mae(pred, target):
    return torch.mean(torch.abs(pred - target))


def l2_regularization(model, target):
    params = [
        param.pow(2).sum()
        for param in model.parameters()
        if param.requires_grad
    ]
    if not params:
        return target.new_tensor(0.0)
    return torch.stack(params).sum()


def compute_ablation_loss(outputs, target, model, lambda_l2):
    criterion = torch.nn.SmoothL1Loss()
    main_loss = criterion(outputs["main_pred"], target)
    l2_loss = l2_regularization(model, target)
    total_loss = main_loss + lambda_l2 * l2_loss

    return {
        "total_loss": total_loss,
        "main_loss": main_loss,
        "l2_loss": l2_loss,
    }


def ensure_feature_files(config):
    missing = [
        path for path in [config.train_features, config.val_features]
        if not os.path.exists(path)
    ]
    if missing:
        missing_text = "\n".join(missing)
        raise FileNotFoundError(
            "Frozen feature files are missing. Run this first:\n"
            "python experiment_2/extract_frozen_features.py\n"
            f"Missing files:\n{missing_text}"
        )


def build_loader(feature_path, batch_size, shuffle):
    dataset = FrozenFeatureDataset(feature_path)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return loader, len(dataset), dataset.metadata


def evaluate(model, loader, device):
    model.eval()
    criterion = torch.nn.SmoothL1Loss()
    total_loss = 0
    total_mse = 0
    total_mae = 0

    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(batch)
            pred = outputs["main_pred"]
            label = batch["label"]
            total_loss += criterion(pred, label).item()
            total_mse += mse(pred, label).item()
            total_mae += mae(pred, label).item()

    return {
        "loss": total_loss / len(loader),
        "mse": total_mse / len(loader),
        "mae": total_mae / len(loader),
    }


def config_payload(config):
    return {
        "batch_size": config.batch_size,
        "lr": config.lr,
        "epochs": config.epochs,
        "lambda_l2": config.lambda_l2,
        "hidden_dim": config.hidden_dim,
        "text_feature_dim": config.text_feature_dim,
        "image_feature_dim": config.image_feature_dim,
    }


def save_checkpoint(path, model, ablation_type, seed, val_metrics, config):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "ablation_type": ablation_type,
            "seed": seed,
            "selection_metric": "val_mae",
            "val_metrics": val_metrics,
            "config": config_payload(config),
        },
        path,
    )


def train_one_ablation(ablation_type, seed, config, loaders, logger):
    set_seed(seed)
    train_loader, val_loader = loaders

    model = FeatureSequenceAblationModel(config, ablation_type).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    best_val_mae = float("inf")
    best_path = os.path.join(config.checkpoint_dir, f"{ablation_type}_seed_{seed}.pth")
    best_metrics = None

    logger.log("")
    logger.log(f"===== Train Ablation: {ablation_type} | seed={seed} =====")

    for epoch in range(config.epochs):
        model.train()
        total_loss = 0
        total_main_loss = 0
        total_l2_loss = 0

        desc = f"{ablation_type} seed {seed} epoch {epoch + 1}"
        for batch in tqdm(train_loader, desc=desc):
            batch = move_batch_to_device(batch, config.device)
            outputs = model(batch)
            label = batch["label"]

            loss_dict = compute_ablation_loss(
                outputs=outputs,
                target=label,
                model=model,
                lambda_l2=config.lambda_l2,
            )
            loss = loss_dict["total_loss"]

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_main_loss += loss_dict["main_loss"].item()
            total_l2_loss += loss_dict["l2_loss"].item()

        train_loss = total_loss / len(train_loader)
        train_main_loss = total_main_loss / len(train_loader)
        train_l2_loss = total_l2_loss / len(train_loader)
        val_metrics = evaluate(model, val_loader, config.device)

        logger.log(
            f"epoch={epoch + 1} "
            f"train_total={train_loss:.6f} "
            f"train_main={train_main_loss:.6f} "
            f"train_l2={train_l2_loss:.6f} "
            f"val_loss={val_metrics['loss']:.6f} "
            f"val_mse={val_metrics['mse']:.6f} "
            f"val_mae={val_metrics['mae']:.6f}"
        )

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_metrics = val_metrics
            save_checkpoint(best_path, model, ablation_type, seed, best_metrics, config)
            logger.log(f"saved_best_by_val_mae={best_path}")

    logger.log(
        f"best {ablation_type} seed={seed}: "
        f"val_loss={best_metrics['loss']:.6f} "
        f"val_mse={best_metrics['mse']:.6f} "
        f"val_mae={best_metrics['mae']:.6f} "
        f"checkpoint={best_path}"
    )

    return {
        "ablation_type": ablation_type,
        "seed": seed,
        "selection_metric": "val_mae",
        "val_loss": best_metrics["loss"],
        "val_mse": best_metrics["mse"],
        "val_mae": best_metrics["mae"],
        "checkpoint": best_path,
        "feature_policy": "frozen_feature_sequence_inputs",
        "label_transform": "none_csv_label_already_log_transformed",
    }


def main():
    config = Config()
    args = parse_args()
    if args.ablation_types is not None:
        config.ablation_types = args.ablation_types
    if args.seeds is not None:
        config.seeds = args.seeds
    if args.epochs is not None:
        config.epochs = args.epochs

    ensure_feature_files(config)
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    logger = RunLogger(config.log_dir, "ablation_train")
    logger.log("===== Ablation Training With Frozen Features =====")
    logger.log(f"Log file: {logger.path}")
    logger.log(f"Device: {config.device}")
    logger.log(f"Feature dir: {config.feature_dir}")
    logger.log(f"Seeds: {config.seeds}")
    logger.log(f"Ablation types: {config.ablation_types}")
    logger.log(f"Train results path: {config.train_results_path}")

    train_loader, train_size, metadata = build_loader(
        config.train_features, config.batch_size, shuffle=True
    )
    val_loader, val_size, _ = build_loader(
        config.val_features, config.batch_size, shuffle=False
    )
    logger.log(f"Samples: train={train_size}, val={val_size}")
    logger.log(f"Feature metadata: {metadata}")

    loaders = (train_loader, val_loader)
    runs = []
    for ablation_type in config.ablation_types:
        for seed in config.seeds:
            runs.append(train_one_ablation(ablation_type, seed, config, loaders, logger))

    payload = {
        "metadata": {
            "label_transform": "none_csv_label_already_log_transformed",
            "feature_policy": "frozen_feature_sequence_inputs",
            "selection_metric": "val_mae",
            "seeds": config.seeds,
            "ablation_types": config.ablation_types,
            "config": config_payload(config),
            "feature_metadata": metadata,
        },
        "runs": runs,
    }
    with open(config.train_results_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    logger.log("Ablation training finished.")


if __name__ == "__main__":
    main()
