import os
import math
from pathlib import Path
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer
from PIL import Image
import torchvision.transforms as transforms


def resolve_pretrained_path(model_name, local_files_only=True):
    model_path = Path(str(model_name))
    if model_path.exists():
        return str(model_path)
    if not local_files_only:
        return model_name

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


class YouTubeDataset(Dataset):
    def __init__(
        self,
        csv_data,
        image_dir,
        tokenizer_name="bert-base-multilingual-cased",
        tokenizer_local_files_only=True,
        max_lengths=None,
        image_size=224,
        use_log_label=True
    ):
        """
        csv_data: pandas.DataFrame
        image_dir: 图像目录
        """

        self.data = csv_data.reset_index(drop=True)
        self.image_dir = image_dir
        tokenizer_name = resolve_pretrained_path(tokenizer_name, tokenizer_local_files_only)
        self.tokenizer = BertTokenizer.from_pretrained(
            tokenizer_name,
            local_files_only=tokenizer_local_files_only,
            fix_mistral_regex=True,
        )
        self.image_size = image_size
        # self.use_log_label = use_log_label
        self.image_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        self.empty_image = self.image_transform(
            Image.new("RGB", (self.image_size, self.image_size), color=(0, 0, 0))
        )

        # ===== 文本字段 =====
        self.text_fields = [
            "title",
            "tags",
            "description",
            "category",
            "user_id"
        ]

        # ===== 最大长度 =====
        self.max_lengths = max_lengths or {
            "title": 32,
            "tags": 32,
            "description": 128,
            "category": 16,
            "user_id": 16
        }

        # ===== 预检查（强烈建议）=====
        self._sanity_check()

    def __len__(self):
        return len(self.data)

    # =========================
    # 初始化检查
    # =========================
    def _sanity_check(self):
        required_columns = [
            "video_id",
            "label",
            "user_subscribers",
            "video_duration",
            "title_length",
            "tag_num",
            "desc_length",
            "day1_popularity"
        ] + self.text_fields

        for col in required_columns:
            if col not in self.data.columns:
                raise ValueError(f"Missing column: {col}")

    # =========================
    # 文本处理
    # =========================
    def _tokenize(self, text, field):
        text = "" if text is None else str(text)

        encoded = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_lengths[field],
            return_tensors="pt"
        )

        return (
            encoded["input_ids"].squeeze(0),
            encoded["attention_mask"].squeeze(0)
        )

    # =========================
    # 图像处理
    # =========================
    def _load_image(self, video_id):
        path = os.path.join(self.image_dir, f"{video_id}.jpg")

        if not os.path.exists(path):
            return self.empty_image.clone()

        try:
            img = Image.open(path).convert("RGB")
        except:
            return self.empty_image.clone()

        return self.image_transform(img)

    # =========================
    # 数值特征
    # =========================
    def _get_numerical(self, row):
        features = [
            row["user_subscribers"],
            row["video_duration"],
            row["title_length"],
            row["tag_num"],
            row["desc_length"],
            row["day1_popularity"]
        ]

        return torch.tensor(features, dtype=torch.float)

    # =========================
    # 标签
    # =========================
    def _get_label(self, row):
        y = float(row["label"])
        return torch.tensor([y], dtype=torch.float)

    # =========================
    # 主入口
    # =========================
    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        # ===== 文本 =====
        text_inputs = {}
        for field in self.text_fields:
            text_inputs[field] = self._tokenize(row[field], field)

        # ===== 图像 =====
        image = self._load_image(row["video_id"])

        # ===== 数值 =====
        num = self._get_numerical(row)

        # ===== 标签 =====
        label = self._get_label(row)

        return {
            "text": text_inputs,
            "image": image,
            "num": num,
            "label": label
        }
