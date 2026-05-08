import sys
import os
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18
from tqdm import tqdm
from transformers import BertModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset import YouTubeDataset, collate_fn, resolve_pretrained_path
from utils import RunLogger


class Config:
    project_root = PROJECT_ROOT
    image_dir = str(project_root / "data" / "images")
    feature_dir = project_root / "features" / "ablation_frozen"
    log_dir = str(project_root / "logs")

    splits = {
        "train": str(project_root / "data" / "csv" / "train.csv"),
        "val": str(project_root / "data" / "csv" / "val.csv"),
        "test": str(project_root / "data" / "csv" / "test.csv"),
    }

    batch_size = 32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bert_name = "bert-base-multilingual-cased"
    local_files_only = True
    text_fields = ["title", "tags", "description", "category", "user_id"]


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


def freeze_model(model):
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def build_resnet_feature_extractor(device):
    backbone = resnet18(pretrained=True)
    feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
    return freeze_model(feature_extractor).to(device)


def extract_split(split_name, csv_path, bert, image_encoder, config, logger):
    df = pd.read_csv(csv_path)
    dataset = YouTubeDataset(
        df,
        config.image_dir,
        tokenizer_name=config.bert_name,
        tokenizer_local_files_only=config.local_files_only,
        use_log_label=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    text_features = []
    image_features = []
    num_features = []
    labels = []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Extract {split_name} frozen features"):
            batch = move_batch_to_device(batch, config.device)

            field_features = []
            for field in config.text_fields:
                input_ids, mask = batch["text"][field]
                outputs = bert(input_ids=input_ids, attention_mask=mask)
                cls = outputs.last_hidden_state[:, 0, :]
                field_features.append(cls.cpu())

            text_features.append(torch.stack(field_features, dim=1))

            img_feat = image_encoder(batch["image"])
            img_feat = img_feat.view(img_feat.size(0), -1)
            image_features.append(img_feat.cpu())

            num_features.append(batch["num"].cpu())
            labels.append(batch["label"].cpu())

    payload = {
        "text": torch.cat(text_features, dim=0),
        "image": torch.cat(image_features, dim=0),
        "num": torch.cat(num_features, dim=0),
        "label": torch.cat(labels, dim=0),
        "text_fields": config.text_fields,
        "bert_name": config.bert_name,
        "text_dim": bert.config.hidden_size,
        "image_dim": 512,
        "label_transform": "none_csv_label_already_log_transformed",
        "encoder_policy": "bert_and_resnet18_frozen_feature_extraction"
    }

    out_path = config.feature_dir / f"{split_name}.pt"
    torch.save(payload, out_path)
    logger.log(
        f"Saved {split_name}: n={len(df)} "
        f"text={tuple(payload['text'].shape)} "
        f"image={tuple(payload['image'].shape)} "
        f"num={tuple(payload['num'].shape)} "
        f"path={out_path}"
    )


def main():
    config = Config()
    config.feature_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(config.log_dir, "ablation_feature_extract")

    logger.log("===== Frozen Feature Extraction =====")
    logger.log(f"Device: {config.device}")
    logger.log(f"BERT: {config.bert_name}")
    bert_path = resolve_pretrained_path(config.bert_name, config.local_files_only)
    logger.log(f"BERT load path: {bert_path}")
    logger.log("Encoder policy: freeze BERT and ResNet18; save features before training.")
    logger.log("Label transform: none; CSV label is used directly.")
    logger.log(f"Feature dir: {config.feature_dir}")

    bert = freeze_model(
        BertModel.from_pretrained(
            bert_path,
            local_files_only=config.local_files_only,
        )
    ).to(config.device)
    image_encoder = build_resnet_feature_extractor(config.device)

    for split_name, csv_path in config.splits.items():
        extract_split(split_name, csv_path, bert, image_encoder, config, logger)

    logger.log("Frozen feature extraction finished.")


if __name__ == "__main__":
    main()
