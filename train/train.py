import torch
from torch.utils.data import DataLoader
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from dataset import YouTubeDataset, collate_fn
from model import FullModel
from utils import RunLogger, TopKCheckpointManager


class Config:
    project_root = Path(__file__).resolve().parents[1]
    train_csv = str(project_root / "data" / "csv" / "train.csv")
    val_csv = str(project_root / "data" / "csv" / "val.csv")
    image_dir = str(project_root / "data" / "images")

    batch_size = 32
    lr = 1e-4
    epochs = 10
    lambda_l2 = 1e-4

    device = "cuda" if torch.cuda.is_available() else "cpu"

    bert_name = "bert-base-multilingual-cased"
    hidden_dim = 256

    checkpoint_dir = str(project_root / "checkpoints" / "top5")
    top_k = 5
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


def l2_regularization(model, target):
    params = [
        param.pow(2).sum()
        for param in model.parameters()
        if param.requires_grad
    ]
    if not params:
        return target.new_tensor(0.0)
    return torch.stack(params).sum()


def compute_main_model_loss(outputs, target, model, lambda_l2):
    criterion = torch.nn.SmoothL1Loss()
    main_loss = criterion(outputs["main_pred"], target)
    l2_loss = l2_regularization(model, target)
    total_loss = main_loss + lambda_l2 * l2_loss
    return {
        "total_loss": total_loss,
        "main_loss": main_loss,
        "l2_loss": l2_loss,
    }


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0
    total_mse = 0
    total_mae = 0

    criterion = torch.nn.SmoothL1Loss()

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

    return (
        total_loss / len(loader),
        total_mse / len(loader),
        total_mae / len(loader)
    )


def log_topk(logger, records):
    logger.log("Current top 5 checkpoints:")
    if not records:
        logger.log("No checkpoints saved yet.")
        return

    for rank, item in enumerate(records, start=1):
        logger.log(
            f"{rank}. epoch={item['epoch']} "
            f"val_loss={item['val_loss']:.6f} "
            f"val_mse={item['val_mse']:.6f} "
            f"val_mae={item['val_mae']:.6f} "
            f"path={item['path']}"
        )


def train():
    config = Config()
    logger = RunLogger(config.log_dir, "train")

    logger.log("===== Train Run =====")
    logger.log(f"Log file: {logger.path}")
    logger.log(f"Device: {config.device}")
    logger.log(f"Epochs: {config.epochs}")
    logger.log(f"Batch size: {config.batch_size}")
    logger.log(f"Learning rate: {config.lr}")
    logger.log(f"lambda_l2: {config.lambda_l2}")
    logger.log(f"Checkpoint dir: {config.checkpoint_dir}")
    logger.log(f"Top K: {config.top_k}")

    train_df = pd.read_csv(config.train_csv)
    val_df = pd.read_csv(config.val_csv)
    logger.log(f"Train samples: {len(train_df)}")
    logger.log(f"Val samples: {len(val_df)}")

    train_set = YouTubeDataset(train_df, config.image_dir)
    val_set = YouTubeDataset(val_df, config.image_dir)

    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_set,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    model = FullModel(config).to(config.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    checkpoint_manager = TopKCheckpointManager(
        checkpoint_dir=config.checkpoint_dir,
        top_k=config.top_k
    )

    for epoch in range(config.epochs):
        model.train()
        total_loss = 0
        total_main_loss = 0
        total_l2_loss = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1} Training"):
            batch = move_batch_to_device(batch, config.device)

            outputs = model(batch)
            label = batch["label"]

            loss_dict = compute_main_model_loss(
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

        val_loss, val_mse, val_mae = evaluate(model, val_loader, config.device)

        logger.log(f"Epoch {epoch + 1}")
        logger.log(f"Train Loss: {train_loss:.4f}")
        logger.log(f"Train Main Loss: {train_main_loss:.4f}")
        logger.log(f"Train L2 Loss:   {train_l2_loss:.4f}")
        logger.log(f"Val SmoothL1 Loss: {val_loss:.4f}")
        logger.log(f"Val MSE:    {val_mse:.4f}")
        logger.log(f"Val MAE:    {val_mae:.4f}")

        saved, records = checkpoint_manager.update(
            model=model,
            epoch=epoch + 1,
            val_loss=val_loss,
            val_mse=val_mse,
            val_mae=val_mae
        )

        if saved:
            logger.log("Checkpoint entered top 5.")
        else:
            logger.log("Checkpoint did not enter top 5.")

        log_topk(logger, records)
        logger.log("")

    logger.log("Training finished.")


if __name__ == "__main__":
    train()
