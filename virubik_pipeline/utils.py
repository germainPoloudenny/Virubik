import os
import random
from typing import Optional

import numpy as np
import torch


def set_seed(seed: Optional[int]) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def state_hash(graph, state: torch.Tensor) -> int:
    encoded = graph.encode_states(state.unsqueeze(0))
    hashed = graph.hasher.make_hashes(encoded)
    return int(hashed[0].item())
