"""ERP（可选深度）打分固定曲率锚点，并预测一个小的终点残差。

前向只有图像和局部清距栅格，没有指令文本。
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .traj_schema import INPUT_HEIGHT, INPUT_WIDTH, MAP_HEIGHT, MAP_WIDTH, RESIDUAL_LIMIT_M


class TrajProposerNet(nn.Module):
    def __init__(self, num_anchors: int, in_channels: int = 4) -> None:
        super().__init__()
        if num_anchors < 1:
            raise ValueError("锚点数量必须为正")
        self.num_anchors = int(num_anchors)
        self.rgb = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 8)),
        )
        self.bev = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        hidden = 48 * 4 * 8 + 8 * 4 * 4
        self.fc = nn.Sequential(nn.Linear(hidden, 128), nn.ReLU(inplace=True))
        self.score = nn.Linear(128, self.num_anchors)
        self.residual = nn.Linear(128, self.num_anchors * 2)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, rgb: torch.Tensor, bev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """rgb: (B, 4, H, W) = RGB + 归一化深度；bev: (B, 1, Mh, Mw) 清距。"""

        visual = self.rgb(rgb).flatten(1)
        geometric = self.bev(bev).flatten(1)
        hidden = self.fc(torch.cat([visual, geometric], dim=1))
        logits = self.score(hidden)
        residual = self.residual(hidden).view(hidden.shape[0], self.num_anchors, 2)
        residual = RESIDUAL_LIMIT_M * torch.tanh(residual)
        return logits, residual


def proposer_loss(
    logits: torch.Tensor,
    residual: torch.Tensor,
    oracle: torch.Tensor,
    residual_target: torch.Tensor,
    collision: torch.Tensor | None = None,
    *,
    residual_weight: float = 0.5,
    collision_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """WTA 交叉熵 + oracle 锚点上的 Huber 残差 + 可选碰撞 hinge。"""

    classification = nn.functional.cross_entropy(logits, oracle)
    batch = torch.arange(logits.shape[0], device=logits.device)
    chosen = residual[batch, oracle]
    regression = nn.functional.smooth_l1_loss(chosen, residual_target)
    if collision is None:
        collision_term = logits.new_zeros(())
    else:
        weights = torch.softmax(logits, dim=-1)
        collision_term = (weights * collision).sum(dim=-1).mean()
    total = classification + residual_weight * regression + collision_weight * collision_term
    parts = {
        "loss": float(total.detach()),
        "ce": float(classification.detach()),
        "huber": float(regression.detach()),
        "collision": float(collision_term.detach()),
    }
    return total, parts


def resize_hw(image, height: int, width: int):
    """最近邻缩放到网络输入。image 是 HWC 或 HW 的 numpy 数组。"""

    import numpy as np

    array = np.asarray(image)
    if array.ndim == 2:
        rows = np.linspace(0, array.shape[0] - 1, height).astype(np.int32)
        cols = np.linspace(0, array.shape[1] - 1, width).astype(np.int32)
        return array[rows][:, cols]
    rows = np.linspace(0, array.shape[0] - 1, height).astype(np.int32)
    cols = np.linspace(0, array.shape[1] - 1, width).astype(np.int32)
    return array[rows][:, cols]


def stack_observation(rgb, depth) -> "torch.Tensor":
    """RGB 用 0–1，深度按 10 m 归一化。缺深度时第 4 通道为 0。"""

    import numpy as np

    color = np.asarray(rgb, dtype=np.float32)
    if color.ndim != 3 or color.shape[-1] != 3:
        raise ValueError("rgb 必须是 HxWx3")
    if color.max() > 1.5:
        color = color / 255.0
    color = resize_hw(color, INPUT_HEIGHT, INPUT_WIDTH)
    if depth is None:
        depth_channel = np.zeros((INPUT_HEIGHT, INPUT_WIDTH), dtype=np.float32)
    else:
        grid = np.asarray(depth, dtype=np.float32)
        if grid.ndim == 3:
            grid = grid[..., 0]
        grid = resize_hw(grid, INPUT_HEIGHT, INPUT_WIDTH)
        depth_channel = np.clip(grid / 10.0, 0.0, 1.0).astype(np.float32)
    stacked = np.concatenate([np.transpose(color, (2, 0, 1)), depth_channel[None]], axis=0)
    if not math.isfinite(float(np.nanmax(stacked))):
        stacked = np.nan_to_num(stacked, nan=0.0, posinf=1.0, neginf=0.0)
    return torch.from_numpy(np.ascontiguousarray(stacked))


def blank_observation() -> "torch.Tensor":
    return torch.zeros(4, INPUT_HEIGHT, INPUT_WIDTH)


def blank_bev() -> "torch.Tensor":
    return torch.zeros(1, MAP_HEIGHT, MAP_WIDTH)
