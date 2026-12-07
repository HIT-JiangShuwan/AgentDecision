"""1 m 限幅执行器：整圈转向 + ≤4 × 0.25 m 前进，碰撞检测与失败判定。

执行规则（与契约一致）
----------------------
* 转向：15°/动作，动作数 ``round(Δθ/15°)``，上限半圈（12 个动作）；
* 前进：0.25 m/动作，``round(d/0.25)`` 个动作，单次决策最多 4 个（≈1 m 上限）；
* 前进途中逐格检测碰撞，碰撞即丢弃剩余前进动作；
* 实际位移 < 0.15 m 或发生碰撞记为一次失败（供“连续 3 次失败 → 左转 90°”使用）；
* 无峰值时左转 30°（2 个动作）重新观测。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config
from .scenes import Scene


@dataclass(frozen=True)
class ExecResult:
    """一次峰值执行的结果。"""

    n_turn: int
    n_fwd: int
    steps: int
    new_pose: tuple[float, float, float]
    collision: bool
    moved_m: float
    failed: bool
    intended_m: float

    def to_dict(self) -> dict[str, float | int | bool]:
        """序列化为字典（日志/训练数据使用）。"""
        return {
            "n_turn": int(self.n_turn),
            "n_fwd": int(self.n_fwd),
            "steps": int(self.steps),
            "collision": bool(self.collision),
            "moved_m": round(float(self.moved_m), 3),
            "failed": bool(self.failed),
        }


def _is_free(scene: Scene, x: float, y: float) -> bool:
    """世界坐标点是否位于自由格。"""
    hy, wx = scene.occ.shape
    r = int(np.floor(y / scene.res))
    c = int(np.floor(x / scene.res))
    if r < 0 or c < 0 or r >= hy or c >= wx:
        return False
    return not bool(scene.occ[r, c])


def turn_toward(
    scene: Scene, pose: tuple[float, float, float], heading_deg: float, cfg: Config
) -> tuple[tuple[float, float, float], int]:
    """按 15°/动作整圈转向到目标相对方位，返回新位姿与转向动作数。"""
    ec = cfg.executor
    n_turn = int(round(heading_deg / ec.turn_step_deg))
    n_turn = int(np.clip(n_turn, -12, 12))
    x, y, theta = pose
    new_theta = float(theta + np.radians(n_turn * ec.turn_step_deg))
    return (x, y, new_theta), n_turn


def move_forward(
    scene: Scene,
    pose: tuple[float, float, float],
    distance_m: float,
    cfg: Config,
    cap_1m: bool = True,
) -> tuple[tuple[float, float, float], int, bool, float]:
    """沿当前朝向前进，返回 ``(新位姿, 实际前进步数, 是否碰撞, 实际位移 m)``。"""
    ec = cfg.executor
    x, y, theta = pose
    n_intended = max(1, int(round(distance_m / ec.fwd_step_m)))
    if cap_1m:
        n_intended = min(n_intended, ec.max_fwd_steps)
    fx, fy = float(np.cos(theta)), float(np.sin(theta))
    n_done = 0
    collision = False
    for _ in range(n_intended):
        nxt_x = x + ec.fwd_step_m * fx
        nxt_y = y + ec.fwd_step_m * fy
        # 半程与终点两次采样，避免 0.25 m 步长跨过 0.2 m 薄墙
        mid_ok = _is_free(scene, x + 0.5 * ec.fwd_step_m * fx, y + 0.5 * ec.fwd_step_m * fy)
        end_ok = _is_free(scene, nxt_x, nxt_y)
        if not (mid_ok and end_ok):
            collision = True
            break
        x, y = nxt_x, nxt_y
        n_done += 1
    moved = n_done * ec.fwd_step_m
    return (x, y, theta), n_done, collision, moved


def execute_peak(
    scene: Scene,
    pose: tuple[float, float, float],
    heading_deg: float,
    distance_m: float,
    cfg: Config,
    cap_1m: bool = True,
) -> ExecResult:
    """执行一个峰值：先整圈转向，再限幅前进；返回执行结果。"""
    ec = cfg.executor
    new_pose, n_turn = turn_toward(scene, pose, heading_deg, cfg)
    n_intended = max(1, int(round(distance_m / ec.fwd_step_m)))
    if cap_1m:
        n_intended = min(n_intended, ec.max_fwd_steps)
    new_pose, n_fwd, collision, moved = move_forward(scene, new_pose, distance_m, cfg, cap_1m=cap_1m)
    failed = bool(collision or moved < ec.fail_disp_m)
    return ExecResult(
        n_turn=n_turn,
        n_fwd=n_fwd,
        steps=n_turn + n_fwd,
        new_pose=new_pose,
        collision=collision,
        moved_m=moved,
        failed=failed,
        intended_m=n_intended * ec.fwd_step_m,
    )


def turn_left(
    scene: Scene, pose: tuple[float, float, float], deg: float, cfg: Config
) -> tuple[tuple[float, float, float], int]:
    """原地左转（无模型恢复动作），返回新位姿与动作数。"""
    ec = cfg.executor
    n = int(round(deg / ec.turn_step_deg))
    x, y, theta = pose
    return (x, y, float(theta + np.radians(n * ec.turn_step_deg))), n
