import torch
import numpy as np


def mse(pred, target):
    return torch.mean((pred - target) ** 2)


def mae(pred, target):
    return torch.mean(torch.abs(pred - target))


# ======================
# Spearman Rank Correlation
# ======================
def spearmanr(pred, target):
    """
    pred, target: torch tensor [N, 1] or [N]
    """

    pred = pred.detach().cpu().numpy().reshape(-1)
    target = target.detach().cpu().numpy().reshape(-1)

    pred_rank = np.argsort(np.argsort(pred))
    target_rank = np.argsort(np.argsort(target))

    pred_rank = pred_rank.astype(np.float32)
    target_rank = target_rank.astype(np.float32)

    pred_rank = (pred_rank - pred_rank.mean()) / (pred_rank.std() + 1e-8)
    target_rank = (target_rank - target_rank.mean()) / (target_rank.std() + 1e-8)

    return (pred_rank * target_rank).mean()