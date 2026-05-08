import torch
from torch.utils.data import Dataset


class FrozenFeatureDataset(Dataset):
    def __init__(self, feature_path):
        payload = torch.load(feature_path, map_location="cpu")

        self.text = payload["text"].float()
        self.image = payload["image"].float()
        self.num = payload["num"].float()
        self.label = payload["label"].float()
        self.metadata = {
            "text_fields": payload.get("text_fields"),
            "bert_name": payload.get("bert_name"),
            "text_dim": payload.get("text_dim"),
            "image_dim": payload.get("image_dim"),
            "label_transform": payload.get("label_transform"),
            "encoder_policy": payload.get("encoder_policy")
        }

    def __len__(self):
        return self.label.size(0)

    def __getitem__(self, idx):
        return {
            "text": self.text[idx],
            "image": self.image[idx],
            "num": self.num[idx],
            "label": self.label[idx]
        }
