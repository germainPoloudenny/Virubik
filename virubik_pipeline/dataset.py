import json
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .graph_factory import action_inverse_map, action_names
from .utils import state_hash


@dataclass
class DatasetMeta:
    puzzle: str
    cube_size: int
    metric: str
    graph_name: Optional[str]
    state_len: int
    vocab_size: int
    action_names: List[str]
    action_inverse: List[int]
    labeling: str
    max_depth: int


def generate_bfs_dataset(graph, max_depth: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    res = graph.bfs(max_diameter=max_depth, return_all_hashes=True)
    dist_by_hash: Dict[int, int] = {}
    hashes_list = []
    distances_list = []

    for depth, layer_hashes in enumerate(res.layers_hashes):
        hashes_np = layer_hashes.cpu().numpy().astype(np.int64)
        hashes_list.append(hashes_np)
        distances_list.append(np.full(hashes_np.shape[0], depth, dtype=np.int32))
        for h in hashes_np.tolist():
            dist_by_hash[int(h)] = depth

    states_out = []
    actions_out = []
    n_actions = len(graph.generators)

    for depth in range(1, len(res.layers)):
        layer_states = res.layers[depth]
        for state in layer_states:
            state_cpu = state.cpu()
            for action_id in range(n_actions):
                next_state = graph.apply_path(state_cpu, [action_id]).squeeze(0)
                next_hash = state_hash(graph, next_state)
                if dist_by_hash.get(next_hash) == depth - 1:
                    states_out.append(state_cpu.numpy())
                    actions_out.append(action_id)

    distance_lookup = {
        "hashes": np.concatenate(hashes_list),
        "distances": np.concatenate(distances_list),
    }
    return np.asarray(states_out, dtype=np.int32), np.asarray(actions_out, dtype=np.int32), distance_lookup


def generate_scramble(
    graph,
    depth: int,
    *,
    rng: random.Random,
    avoid_backtracking: bool = True,
) -> Tuple[torch.Tensor, List[int]]:
    inverse_map = action_inverse_map(graph)
    n_actions = len(graph.generators)
    state = graph.central_state.clone()
    prev_action = None
    actions_taken = []

    for _ in range(depth):
        action_id = rng.randrange(n_actions)
        if avoid_backtracking and prev_action is not None:
            while action_id == inverse_map[prev_action]:
                action_id = rng.randrange(n_actions)
        state = graph.apply_path(state, [action_id]).squeeze(0)
        actions_taken.append(action_id)
        prev_action = action_id

    inverse_actions = [inverse_map[a] for a in reversed(actions_taken)]
    return state, inverse_actions


def generate_scramble_dataset(
    graph,
    *,
    num_scrambles: int,
    min_depth: int,
    max_depth: int,
    seed: Optional[int] = None,
    avoid_backtracking: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    inverse_map = action_inverse_map(graph)
    n_actions = len(graph.generators)

    states_out = []
    actions_out = []

    for _ in range(num_scrambles):
        state = graph.central_state.clone()
        prev_action = None
        depth = rng.randint(min_depth, max_depth)
        for _ in range(depth):
            action_id = rng.randrange(n_actions)
            if avoid_backtracking and prev_action is not None:
                while action_id == inverse_map[prev_action]:
                    action_id = rng.randrange(n_actions)
            state = graph.apply_path(state, [action_id]).squeeze(0)
            states_out.append(state.cpu().numpy())
            actions_out.append(inverse_map[action_id])
            prev_action = action_id

    return np.asarray(states_out, dtype=np.int32), np.asarray(actions_out, dtype=np.int32)


def save_dataset(
    out_path: str,
    states: np.ndarray,
    actions: np.ndarray,
    meta: DatasetMeta,
    distance_lookup: Optional[Dict[str, np.ndarray]] = None,
) -> None:
    np.savez_compressed(out_path, states=states, actions=actions)
    meta_path = out_path.replace(".npz", "") + ".json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta.__dict__, f, indent=2, sort_keys=True)

    if distance_lookup:
        dist_path = out_path.replace(".npz", "") + "_distance.npz"
        np.savez_compressed(dist_path, **distance_lookup)


def build_meta(
    *,
    graph,
    cube_size: int,
    metric: str,
    graph_name: Optional[str],
    labeling: str,
    max_depth: int,
    states: np.ndarray,
) -> DatasetMeta:
    return DatasetMeta(
        puzzle="rubik_cube" if graph_name is None else "custom",
        cube_size=cube_size,
        metric=metric,
        graph_name=graph_name,
        state_len=int(states.shape[1]),
        vocab_size=int(states.max()) + 1,
        action_names=action_names(graph),
        action_inverse=action_inverse_map(graph),
        labeling=labeling,
        max_depth=max_depth,
    )
