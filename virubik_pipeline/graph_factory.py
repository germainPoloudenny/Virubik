from typing import List, Optional

from cayleypy import CayleyGraph, prepare_graph
from cayleypy.graphs_lib import Puzzles


def build_graph(
    *,
    cube_size: int,
    metric: str,
    graph_name: Optional[str] = None,
    device: str = "cpu",
) -> CayleyGraph:
    if graph_name:
        definition = prepare_graph(graph_name)
    else:
        definition = Puzzles.rubik_cube(cube_size, metric)
    return CayleyGraph(definition, device=device)


def action_names(graph: CayleyGraph) -> List[str]:
    names = getattr(graph.definition, "generator_names", None)
    if names:
        return list(names)
    return [f"g{i}" for i in range(len(graph.generators))]


def action_inverse_map(graph: CayleyGraph) -> List[int]:
    inverse_map = getattr(graph.definition, "generators_inverse_map", None)
    if inverse_map:
        return list(inverse_map)
    return list(range(len(graph.generators)))
