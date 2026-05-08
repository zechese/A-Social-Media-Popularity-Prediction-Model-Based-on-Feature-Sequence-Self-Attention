import json
import os

import torch


class TopKCheckpointManager:
    def __init__(self, checkpoint_dir, top_k=5, manifest_name="top5_manifest.json"):
        self.checkpoint_dir = checkpoint_dir
        self.top_k = top_k
        self.manifest_path = os.path.join(checkpoint_dir, manifest_name)
        self.records = []
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def update(self, model, epoch, val_loss, val_mse, val_mae):
        record = {
            "epoch": epoch,
            "val_loss": float(val_loss),
            "val_mse": float(val_mse),
            "val_mae": float(val_mae),
            "path": self._checkpoint_path(epoch, val_loss)
        }

        should_save = (
            len(self.records) < self.top_k
            or val_loss < max(item["val_loss"] for item in self.records)
        )
        if not should_save:
            return False, self.records

        torch.save(model.state_dict(), record["path"])
        self.records.append(record)
        self.records = sorted(self.records, key=lambda item: item["val_loss"])

        while len(self.records) > self.top_k:
            removed = self.records.pop()
            if os.path.exists(removed["path"]):
                os.remove(removed["path"])

        self._save_manifest()
        return True, self.records

    def _checkpoint_path(self, epoch, val_loss):
        filename = f"top_epoch_{epoch:03d}_val_{val_loss:.6f}.pth"
        return os.path.join(self.checkpoint_dir, filename)

    def _save_manifest(self):
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(self.records, f, indent=2)


def load_topk_manifest(checkpoint_dir, manifest_name="top5_manifest.json"):
    manifest_path = os.path.join(checkpoint_dir, manifest_name)
    if not os.path.exists(manifest_path):
        return []

    with open(manifest_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    return sorted(records, key=lambda item: item["val_loss"])
