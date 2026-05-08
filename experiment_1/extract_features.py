import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm
from transformers import BertModel, BertTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset import resolve_pretrained_path

try:
    from torchvision.models import ResNet18_Weights, resnet18
except ImportError:
    from torchvision.models import resnet18
    ResNet18_Weights = None


ROOT = PROJECT_ROOT
DATA_DIR = ROOT / "data" / "csv"
SAVE_DIR = ROOT / "features"
IMAGE_DIR = ROOT / "data" / "images"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

TEXT_COLUMNS = ["title", "tags", "description", "category", "user_id"]
NUM_COLUMNS = [
    "user_subscribers",
    "video_duration",
    "title_length",
    "tag_num",
    "desc_length",
    "day1_popularity",
]


def build_resnet() -> nn.Module:
    if ResNet18_Weights is None:
        model = resnet18(pretrained=True)
    else:
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Identity()
    return model.to(DEVICE).eval()


def batched(items, batch_size):
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def build_texts(df: pd.DataFrame) -> list[str]:
    return df[TEXT_COLUMNS].fillna("").astype(str).agg(" ".join, axis=1).tolist()


def encode_text(df: pd.DataFrame, tokenizer, bert, batch_size: int, max_length: int) -> np.ndarray:
    texts = build_texts(df)
    feats = []

    for batch in tqdm(list(batched(texts, batch_size)), desc="Text"):
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=max_length,
        )
        inputs = {key: value.to(DEVICE, non_blocking=True) for key, value in inputs.items()}

        with torch.inference_mode(), torch.autocast("cuda", enabled=USE_AMP):
            out = bert(**inputs)
            cls = out.last_hidden_state[:, 0, :]

        feats.append(cls.detach().float().cpu().numpy())

    return np.concatenate(feats, axis=0).astype(np.float32, copy=False)


def load_image_tensor(video_id: str, transform) -> torch.Tensor | None:
    path = IMAGE_DIR / f"{video_id}.jpg"
    try:
        with Image.open(path) as img:
            return transform(img.convert("RGB"))
    except (OSError, FileNotFoundError):
        return None


def encode_images(df: pd.DataFrame, resnet, transform, batch_size: int) -> np.ndarray:
    video_ids = df["video_id"].astype(str).tolist()
    output = np.zeros((len(video_ids), 512), dtype=np.float32)

    for start in tqdm(range(0, len(video_ids), batch_size), desc="Image"):
        tensors = []
        positions = []
        for offset, video_id in enumerate(video_ids[start:start + batch_size]):
            tensor = load_image_tensor(video_id, transform)
            if tensor is not None:
                tensors.append(tensor)
                positions.append(start + offset)

        if not tensors:
            continue

        batch = torch.stack(tensors).to(DEVICE, non_blocking=True)
        with torch.inference_mode(), torch.autocast("cuda", enabled=USE_AMP):
            features = resnet(batch)

        output[positions] = features.detach().float().cpu().numpy()

    return output


def split_outputs_exist(split: str) -> bool:
    expected = [
        SAVE_DIR / f"{split}_text.npy",
        SAVE_DIR / f"{split}_img.npy",
        SAVE_DIR / f"{split}_num.npy",
        SAVE_DIR / f"{split}_label.npy",
    ]
    return all(path.exists() for path in expected)


def process_split(split: str, args, tokenizer, bert, resnet, transform) -> None:
    if args.skip_existing and split_outputs_exist(split):
        print(f"Skipping {split}: feature files already exist.")
        return

    print(f"Processing {split}...")
    df = pd.read_csv(DATA_DIR / f"{split}.csv")

    text_feat = encode_text(df, tokenizer, bert, args.text_batch_size, args.max_length)
    img_feat = encode_images(df, resnet, transform, args.image_batch_size)
    num_feat = df[NUM_COLUMNS].fillna(0).to_numpy(dtype=np.float32)
    label = df["label"].to_numpy(dtype=np.float32)

    np.save(SAVE_DIR / f"{split}_text.npy", text_feat)
    np.save(SAVE_DIR / f"{split}_img.npy", img_feat)
    np.save(SAVE_DIR / f"{split}_num.npy", num_feat)
    np.save(SAVE_DIR / f"{split}_label.npy", label)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--text-batch-size", type=int, default=64)
    parser.add_argument("--image-batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    bert_path = resolve_pretrained_path("bert-base-multilingual-cased", local_files_only=True)
    tokenizer = BertTokenizer.from_pretrained(
        bert_path,
        local_files_only=True,
        fix_mistral_regex=True,
    )
    bert = BertModel.from_pretrained(
        bert_path,
        local_files_only=True,
    ).to(DEVICE).eval()
    resnet = build_resnet()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    print(f"Device: {DEVICE}")
    for split in args.splits:
        process_split(split, args, tokenizer, bert, resnet, transform)


if __name__ == "__main__":
    main()
