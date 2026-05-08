import torch


def collate_fn(batch):
    # ===== 文本 =====
    text_batch = {}
    fields = batch[0]["text"].keys()

    for field in fields:
        input_ids = torch.stack([b["text"][field][0] for b in batch])
        masks = torch.stack([b["text"][field][1] for b in batch])
        text_batch[field] = (input_ids, masks)

    # ===== 图像 =====
    images = torch.stack([b["image"] for b in batch])

    # ===== 数值 =====
    nums = torch.stack([b["num"] for b in batch])

    # ===== 标签 =====
    labels = torch.stack([b["label"] for b in batch])

    return {
        "text": text_batch,
        "image": images,
        "num": nums,
        "label": labels
    }
