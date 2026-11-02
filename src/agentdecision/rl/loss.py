"""锚点决策上的 clip-higher。每个锚点一个样本，不按轨迹长度加权。"""

from __future__ import annotations

import torch


def dapo_loss(
    new_logprob: torch.Tensor,
    old_logprob: torch.Tensor,
    advantage: torch.Tensor,
    *,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
) -> tuple[torch.Tensor, torch.Tensor]:
    ratio = torch.exp(new_logprob - old_logprob)
    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    return -surrogate.mean(), ratio
