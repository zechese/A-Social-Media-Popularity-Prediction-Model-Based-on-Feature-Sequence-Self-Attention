import os
from pathlib import Path

import torch
import pandas as pd
from torch.utils.data import DataLoader

from dataset import YouTubeDataset, collate_fn
from model import FullModel
from utils import RunLogger, load_topk_manifest


class Config:
    project_root = Path(__file__).resolve().parents[1]
    test_csv = str(project_root / "data" / "csv" / "test.csv")
    image_dir = str(project_root / "data" / "images")

    batch_size = 8
    device = "cuda" if torch.cuda.is_available() else "cpu"

    bert_name = "bert-base-multilingual-cased"
    hidden_dim = 256

    checkpoint_dir = str(project_root / "checkpoints" / "top5")
    fallback_model_path = str(project_root / "checkpoints" / "best_model.pth")
    log_dir = str(project_root / "logs")


def move_batch_to_device(batch, device):
    for k in batch:
        if k != "text":
            batch[k] = batch[k].to(device)
        else:
            for f in batch["text"]:
                batch["text"][f] = (
                    batch["text"][f][0].to(device),
                    batch["text"][f][1].to(device)
                )
    return batch


def mae(pred, target):
    return torch.mean(torch.abs(pred - target))


def mse(pred, target):
    return torch.mean((pred - target) ** 2)


def evaluate_model(model, loader, device):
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

            loss = criterion(pred, label)
            squared_error = mse(pred, label)
            m = mae(pred, label)

            total_loss += loss.item()
            total_mse += squared_error.item()
            total_mae += m.item()

    return {
        "smooth_l1": total_loss / len(loader),
        "mse": total_mse / len(loader),
        "mae": total_mae / len(loader)
    }


def resolve_checkpoints(config):
    records = load_topk_manifest(config.checkpoint_dir)
    records = [
        item for item in records
        if os.path.exists(item["path"])
    ]

    if records:
        return records

    if os.path.exists(config.fallback_model_path):
        return [{
            "epoch": None,
            "val_loss": None,
            "val_mse": None,
            "val_mae": None,
            "path": config.fallback_model_path
        }]

    return []


def evaluate():
    config = Config()
    logger = RunLogger(config.log_dir, "test")

    logger.log("===== Test Run =====")
    logger.log(f"Log file: {logger.path}")
    logger.log(f"Device: {config.device}")
    logger.log(f"Checkpoint dir: {config.checkpoint_dir}")

    df = pd.read_csv(config.test_csv)
    dataset = YouTubeDataset(df, config.image_dir)
    logger.log(f"Test samples: {len(df)}")

    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    checkpoint_records = resolve_checkpoints(config)
    if not checkpoint_records:
        logger.log("No checkpoint found for testing.")
        return

    logger.log(f"Checkpoints to test: {len(checkpoint_records)}")

    results = []
    for rank, record in enumerate(checkpoint_records, start=1):
        logger.log("")
        logger.log(f"===== Test Checkpoint {rank} =====")
        logger.log(f"Path: {record['path']}")
        if record["epoch"] is not None:
            logger.log(f"Train epoch: {record['epoch']}")
            logger.log(f"Val SmoothL1 Loss: {record['val_loss']:.6f}")
            logger.log(f"Val MSE: {record['val_mse']:.6f}")
            logger.log(f"Val MAE: {record['val_mae']:.6f}")

        model = FullModel(config).to(config.device)
        try:
            state_dict = torch.load(record["path"], map_location=config.device)
            model.load_state_dict(state_dict)
        except RuntimeError as exc:
            logger.log(f"Skipped checkpoint because it does not match the model: {exc}")
            continue

        metrics = evaluate_model(model, loader, config.device)
        results.append({
            "rank": rank,
            "path": record["path"],
            "epoch": record["epoch"],
            **metrics
        })

        logger.log(f"Test SmoothL1 Loss: {metrics['smooth_l1']:.4f}")
        logger.log(f"Test MSE: {metrics['mse']:.4f}")
        logger.log(f"Test MAE: {metrics['mae']:.4f}")

    logger.log("")
    logger.log("===== Test Summary =====")
    if not results:
        logger.log("No checkpoint was tested successfully.")
        return

    for item in results:
        logger.log(
            f"rank={item['rank']} "
            f"epoch={item['epoch']} "
            f"smooth_l1={item['smooth_l1']:.6f} "
            f"mse={item['mse']:.6f} "
            f"mae={item['mae']:.6f} "
            f"path={item['path']}"
        )


if __name__ == "__main__":
    evaluate()
