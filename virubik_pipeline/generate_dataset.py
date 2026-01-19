import argparse
import os

from .dataset import (
    build_meta,
    generate_bfs_dataset,
    generate_scramble_dataset,
    save_dataset,
)
from .graph_factory import build_graph
from .utils import ensure_dir, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate supervised datasets for Rubik's cube policies.")
    parser.add_argument("--cube-size", type=int, default=2)
    parser.add_argument("--metric", type=str, default="QTM")
    parser.add_argument("--graph-name", type=str, default=None)
    parser.add_argument("--mode", choices=["bfs", "scramble"], default="scramble")
    parser.add_argument("--max-depth", type=int, default=7)
    parser.add_argument("--min-depth", type=int, default=1)
    parser.add_argument("--num-scrambles", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/dataset.npz")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        ensure_dir(out_dir)

    graph = build_graph(
        cube_size=args.cube_size,
        metric=args.metric,
        graph_name=args.graph_name,
        device="cpu",
    )

    if args.mode == "bfs":
        states, actions, distance_lookup = generate_bfs_dataset(graph, args.max_depth)
    else:
        states, actions = generate_scramble_dataset(
            graph,
            num_scrambles=args.num_scrambles,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
            seed=args.seed,
        )
        distance_lookup = None

    meta = build_meta(
        graph=graph,
        cube_size=args.cube_size,
        metric=args.metric,
        graph_name=args.graph_name,
        labeling=args.mode,
        max_depth=args.max_depth,
        states=states,
    )

    save_dataset(args.out, states, actions, meta, distance_lookup=distance_lookup)


if __name__ == "__main__":
    main()
