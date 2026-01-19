from dataclasses import dataclass
from typing import Optional

import math
import torch
from torch import nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        device = x.device
        position = torch.arange(seq_len, device=device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, device=device) * (-math.log(10000.0) / self.d_model)
        )
        pe = torch.zeros(seq_len, self.d_model, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)


@dataclass
class ModelConfig:
    vocab_size: int
    action_size: int
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    dropout: float = 0.1


class StatePolicy(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_enc = SinusoidalPositionalEncoding(config.d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_model * 4,
            dropout=config.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.n_layers)
        self.policy_head = nn.Linear(config.d_model, config.action_size)

    def forward(self, state_tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(state_tokens)
        x = x + self.pos_enc(x)
        x = self.encoder(x)
        pooled = x.mean(dim=1)
        return self.policy_head(pooled)


def load_model(checkpoint_path: str, device: str = "cpu") -> StatePolicy:
    payload = torch.load(checkpoint_path, map_location=device)
    config = ModelConfig(**payload["config"])
    model = StatePolicy(config)
    model.load_state_dict(payload["state_dict"])
    return model


def save_model(model: StatePolicy, checkpoint_path: str) -> None:
    payload = {
        "config": model.config.__dict__,
        "state_dict": model.state_dict(),
    }
    torch.save(payload, checkpoint_path)
