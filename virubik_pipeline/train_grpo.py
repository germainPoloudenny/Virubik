import argparse
import json
import os
import random

import numpy as np
import torch

from .dataset import generate_scramble
from .graph_factory import build_graph
from .model import load_model, save_model
from .rollout import reward_from_distance, reward_from_oracle, rollout_policy
from .utils import ensure_dir, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPO finetuning for Rubik's cube policies.")
    parser.add_argument("--cube-size", type=int, default=2)
    parser.add_argument("--metric", type=str, default="QTM")
    parser.add_argument("--graph-name", type=str, default=None)
    parser.add_argument("--init-checkpoint", type=str, required=True)
    parser.add_argument("--distance-lookup", type=str, default=None)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--scramble-min-depth", type=int, default=1)
    parser.add_argument("--scramble-max-depth", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--kl-coef", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-dir", type=str, default="runs/grpo")
    return parser.parse_args()


def load_distance_lookup(path: str) -> dict:
    data = np.load(path)
    hashes = data["hashes"].astype(np.int64)
    distances = data["distances"].astype(np.int32)
    return {int(h): int(d) for h, d in zip(hashes.tolist(), distances.tolist())}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    ensure_dir(args.out_dir)

    device = torch.device(args.device)
    graph = build_graph(
        cube_size=args.cube_size,
        metric=args.metric,
        graph_name=args.graph_name,
        device=args.device,
    )

    model = load_model(args.init_checkpoint, device=args.device).to(device)
    model.train()

    ref_model = None
    if args.kl_coef > 0:
        ref_model = load_model(args.init_checkpoint, device=args.device).to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False

    distance_lookup = load_distance_lookup(args.distance_lookup) if args.distance_lookup else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = random.Random(args.seed)

    history = []

    for step in range(1, args.steps + 1):
        loss_terms = []
        rewards_all = []
        solved_count = 0

        for _ in range(args.batch_size):
            depth = rng.randint(args.scramble_min_depth, args.scramble_max_depth)
            start_state, oracle_actions = generate_scramble(graph, depth, rng=rng)

            rollout_rewards = []
            rollout_data = []

            for _ in range(args.group_size):
                actions, logprob_sum, final_state, solved, kl_sum = rollout_policy(
                    graph,
                    model,
                    start_state,
                    max_steps=args.max_steps,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    ref_model=ref_model,
                )

                if distance_lookup:
                    reward = reward_from_distance(
                        distance_lookup,
                        graph,
                        start_state,
                        final_state,
                        solved=solved,
                    )
                else:
                    reward = reward_from_oracle(actions, oracle_actions, solved=solved)

                rollout_rewards.append(reward)
                rollout_data.append((logprob_sum, kl_sum))
                solved_count += int(solved)

            baseline = float(sum(rollout_rewards) / len(rollout_rewards))
            for (logprob_sum, kl_sum), reward in zip(rollout_data, rollout_rewards):
                advantage = reward - baseline
                loss = -logprob_sum * advantage
                if args.kl_coef > 0:
                    loss = loss + args.kl_coef * kl_sum
                loss_terms.append(loss)

            rewards_all.extend(rollout_rewards)

        if loss_terms:
            loss_tensor = torch.stack(loss_terms).mean()
            optimizer.zero_grad()
            loss_tensor.backward()
            optimizer.step()
            loss_value = float(loss_tensor.item())
        else:
            loss_value = 0.0

        stats = {
            "step": step,
            "loss": loss_value,
            "reward_mean": float(sum(rewards_all) / max(1, len(rewards_all))),
            "reward_max": float(max(rewards_all)) if rewards_all else 0.0,
            "solved_rate": solved_count / max(1, args.batch_size * args.group_size),
        }
        history.append(stats)

        if step % 10 == 0:
            save_model(model, os.path.join(args.out_dir, "model.pt"))

    save_model(model, os.path.join(args.out_dir, "model.pt"))
    with open(os.path.join(args.out_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
