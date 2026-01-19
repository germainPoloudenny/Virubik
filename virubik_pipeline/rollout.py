from typing import List, Optional, Tuple

import torch

from .utils import state_hash


def _sample_action(logits: torch.Tensor, temperature: float, top_k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if temperature != 1.0:
        logits = logits / temperature
    if top_k > 0:
        values, indices = logits.topk(top_k, dim=-1)
        masked = torch.full_like(logits, -1e9)
        masked.scatter_(1, indices, values)
        logits = masked
    dist = torch.distributions.Categorical(logits=logits)
    action = dist.sample()
    logprob = dist.log_prob(action)
    return action, logprob


def rollout_policy(
    graph,
    model,
    start_state: torch.Tensor,
    *,
    max_steps: int,
    temperature: float = 1.0,
    top_k: int = 0,
    ref_model=None,
) -> Tuple[List[int], torch.Tensor, torch.Tensor, bool, torch.Tensor]:
    state = start_state.clone()
    actions = []
    logprobs = []
    kl_terms = []

    for _ in range(max_steps):
        logits = model(state.unsqueeze(0))
        action, logprob = _sample_action(logits, temperature, top_k)
        if ref_model is not None:
            with torch.no_grad():
                ref_logits = ref_model(state.unsqueeze(0))
                ref_logprob = torch.log_softmax(ref_logits, dim=-1).gather(1, action.unsqueeze(0)).squeeze(0)
            kl_terms.append((logprob - ref_logprob).squeeze(0))
        action_id = int(action.item())
        actions.append(action_id)
        logprobs.append(logprob.squeeze(0))
        state = graph.apply_path(state, [action_id]).squeeze(0).detach()
        if torch.equal(state, graph.central_state):
            kl_sum = torch.stack(kl_terms).sum() if kl_terms else torch.tensor(0.0, device=logprob.device)
            return actions, torch.stack(logprobs).sum(), state, True, kl_sum

    kl_sum = torch.stack(kl_terms).sum() if kl_terms else torch.tensor(0.0, device=logprob.device)
    return actions, torch.stack(logprobs).sum(), state, False, kl_sum


def reward_from_distance(
    distance_lookup: dict,
    graph,
    start_state: torch.Tensor,
    final_state: torch.Tensor,
    *,
    solved: bool,
    solved_bonus: float = 1.0,
) -> float:
    start_hash = state_hash(graph, start_state)
    final_hash = state_hash(graph, final_state)
    d0 = distance_lookup.get(start_hash)
    d1 = distance_lookup.get(final_hash)
    if d0 is None or d1 is None:
        return solved_bonus if solved else 0.0
    reward = float(d0 - d1)
    if solved:
        reward += solved_bonus
    return reward


def reward_from_oracle(
    actions: List[int],
    oracle_actions: List[int],
    *,
    solved: bool,
    solved_bonus: float = 1.0,
) -> float:
    match = 0
    for a, o in zip(actions, oracle_actions):
        if a != o:
            break
        match += 1
    reward = match / max(1, len(oracle_actions))
    if solved:
        reward += solved_bonus
    return float(reward)
