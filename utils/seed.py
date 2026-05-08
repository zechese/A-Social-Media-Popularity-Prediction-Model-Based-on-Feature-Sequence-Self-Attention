import random
import numpy as np
import torch


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 保证可复现（但可能降低速度）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
