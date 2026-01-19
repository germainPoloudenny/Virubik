import argparse
import random

import torch

from .dataset import generate_scramble
from .graph_factory import build_graph
from .model import load_model
from .rollout import rollout_policy
from .utils import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained policy with random scrambles.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--cube-size", type=int, default=2)
    parser.add_argument("--metric", type=str, default="QTM")
    parser.add_argument("--graph-name", type=str, default=None)
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--scramble-min-depth", type=int, default=1)
    parser.add_argument("--scramble-max-depth", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    rng = random.Random(args.seed)

    graph = build_graph(
        cube_size=args.cube_size,
        metric=args.metric,
        graph_name=args.graph_name,
        device=args.device,
    )
    model = load_model(args.checkpoint, device=args.device)
    model.eval()

    solved = 0
    steps_total = 0

    for _ in range(args.num_episodes):
        depth = rng.randint(args.scramble_min_depth, args.scramble_max_depth)
        start_state, _ = generate_scramble(graph, depth, rng=rng)
        actions, _, _, solved_flag, _ = rollout_policy(
            graph,
            model,
            start_state,
            max_steps=args.max_steps,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        solved += int(solved_flag)
        steps_total += len(actions)

    print(f"Solved rate: {solved}/{args.num_episodes}")
    print(f"Avg steps: {steps_total / max(1, args.num_episodes):.2f}")


if __name__ == "__main__":
    main()
