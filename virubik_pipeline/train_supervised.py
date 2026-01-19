import argparse
import json
import os

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .model import ModelConfig, StatePolicy, save_model
from .utils import ensure_dir, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Supervised training for Rubik's cube policy.")
    parser.add_argument("--data", type=str, default="data/dataset.npz")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-dir", type=str, default="runs/supervised")
    return parser.parse_args()


def load_meta(path: str) -> dict:
    meta_path = path.replace(".npz", "") + ".json"
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    ensure_dir(args.out_dir)

    data = np.load(args.data)
    states = torch.tensor(data["states"], dtype=torch.long)
    actions = torch.tensor(data["actions"], dtype=torch.long)

    meta = load_meta(args.data)
    config = ModelConfig(
        vocab_size=int(meta["vocab_size"]),
        action_size=len(meta["action_names"]),
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
    )

    device = torch.device(args.device)
    model = StatePolicy(config).to(device)

    num_samples = states.size(0)
    perm = torch.randperm(num_samples)
    split = int(num_samples * (1 - args.val_split))
    train_idx = perm[:split]
    val_idx = perm[split:]

    train_ds = TensorDataset(states[train_idx], actions[train_idx])
    val_ds = TensorDataset(states[val_idx], actions[val_idx])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_val = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for batch_states, batch_actions in train_loader:
            batch_states = batch_states.to(device)
            batch_actions = batch_actions.to(device)
            logits = model(batch_states)
            loss = criterion(logits, batch_actions)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_states.size(0)

        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_states, batch_actions in val_loader:
                batch_states = batch_states.to(device)
                batch_actions = batch_actions.to(device)
                logits = model(batch_states)
                loss = criterion(logits, batch_actions)
                val_loss += loss.item() * batch_states.size(0)
                preds = logits.argmax(dim=-1)
                correct += (preds == batch_actions).sum().item()
                total += batch_actions.size(0)

        train_loss /= len(train_ds)
        val_loss /= max(1, len(val_ds))
        val_acc = correct / max(1, total)

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})

        if val_loss < best_val:
            best_val = val_loss
            save_model(model, os.path.join(args.out_dir, "model.pt"))

    with open(os.path.join(args.out_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    with open(os.path.join(args.out_dir, "train_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"data": args.data, **config.__dict__}, f, indent=2)


if __name__ == "__main__":
    main()
