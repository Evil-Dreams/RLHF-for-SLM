"""B5: Direct human-reward REINFORCE with leave-one-out baseline and completion-only masking."""

from __future__ import annotations

from typing import Any

import torch


def leave_one_out_advantages(reward_a: float, reward_b: float) -> tuple[float, float]:
    """For two samples (winner=1, loser=0), leave-one-out advantage is r_i - r_other."""
    return reward_a - reward_b, reward_b - reward_a


def compute_completion_logprob_and_loss(
    model: Any,
    prompt_ids: torch.Tensor,
    completion_ids: torch.Tensor,
    advantage: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute completion-only summed log-prob and REINFORCE loss (-advantage * sum_logp).

    Prompt tokens are strictly masked out (only completion tokens contribute to loss and gradients).
    """
    if prompt_ids.dim() != 1 or completion_ids.dim() != 1:
        raise ValueError("prompt_ids and completion_ids must be 1D tensors")
    if completion_ids.numel() == 0:
        raise ValueError("completion_ids must be non-empty")

    full_ids = torch.cat([prompt_ids, completion_ids], dim=0).unsqueeze(0)
    device = next(model.parameters()).device
    full_ids = full_ids.to(device)

    logits = model(input_ids=full_ids).logits
    # Shift logits & targets for next-token prediction
    shift_logits = logits[:, :-1, :]
    shift_labels = full_ids[:, 1:]

    log_probs = torch.log_softmax(shift_logits, dim=-1)
    token_logps = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)

    # Mask: exclude prompt prediction positions; keep only completion token positions
    prompt_len = prompt_ids.numel()
    # Position (prompt_len - 1) in shift_labels predicts the first completion token
    start_idx = max(0, prompt_len - 1)
    completion_mask = torch.zeros_like(shift_labels, dtype=torch.float32)
    completion_mask[:, start_idx:] = 1.0

    summed_logp = (token_logps * completion_mask).sum()
    loss = -float(advantage) * summed_logp
    return summed_logp, loss


def reinforce_pair_step(
    *,
    model: Any,
    optimizer: torch.optim.Optimizer,
    current_policy_version: str,
    rollout_policy_version: str,
    prompt_ids: torch.Tensor,
    winner_ids: torch.Tensor,
    loser_ids: torch.Tensor,
    reward_winner: float = 1.0,
    reward_loser: float = 0.0,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """Execute one fresh on-policy REINFORCE step with leave-one-out baseline.

    Rejects stale rollouts whose `rollout_policy_version != current_policy_version` (T07).
    """
    if rollout_policy_version != current_policy_version:
        raise ValueError(
            f"Stale rollout rejected: rollout policy '{rollout_policy_version}' != current '{current_policy_version}'"
        )

    adv_w, adv_l = leave_one_out_advantages(reward_winner, reward_loser)
    if adv_w == 0.0 and adv_l == 0.0:
        return {"loss": 0.0, "adv_winner": 0.0, "adv_loser": 0.0, "grad_norm": 0.0}

    model.train()
    optimizer.zero_grad()

    _, loss_w = compute_completion_logprob_and_loss(model, prompt_ids, winner_ids, adv_w)
    _, loss_l = compute_completion_logprob_and_loss(model, prompt_ids, loser_ids, adv_l)
    total_loss = 0.5 * (loss_w + loss_l)
    total_loss.backward()

    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm))
    optimizer.step()

    return {
        "loss": float(total_loss.detach().cpu()),
        "adv_winner": adv_w,
        "adv_loser": adv_l,
        "grad_norm": grad_norm,
    }
