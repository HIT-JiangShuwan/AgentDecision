"""把选中的世界坐标路点收成离散转向和前进。"""

from __future__ import annotations

import math
from typing import Sequence

STOP = 0
FORWARD = 1
LEFT = 2
RIGHT = 3
MAX_FORWARD_STEPS = 4


def left_angle_rad(forward: Sequence[float], delta: Sequence[float]) -> float:
    """从当前水平朝向到目标水平位移的逆时针角。正值表示目标在左侧。"""

    fx, fz = float(forward[0]), float(forward[2])
    dx, dz = float(delta[0]), float(delta[2])
    ahead = fx * dx + fz * dz
    left = dx * fz - dz * fx
    return math.atan2(left, ahead)


def plan_waypoint_actions(
    forward: Sequence[float],
    origin: Sequence[float],
    world: Sequence[float],
    distance_m: float,
    *,
    turn_deg: float = 15.0,
    step_m: float = 0.25,
    max_distance_m: float | None = None,
) -> list[int]:
    """先转到路点方向，再按距离走若干个前进步。max_distance_m 限制一次前进距离。"""

    delta = (float(world[0]) - float(origin[0]), 0.0, float(world[2]) - float(origin[2]))
    if math.hypot(delta[0], delta[2]) < 1e-4:
        angle = 0.0
    else:
        angle = left_angle_rad(forward, delta)
    turns = int(round(abs(math.degrees(angle)) / turn_deg))
    turns = min(turns, int(round(180.0 / turn_deg)))
    turn = LEFT if angle > 0.0 else RIGHT
    steps = max(1, int(round(float(distance_m) / step_m)))
    if max_distance_m is not None:
        steps = min(steps, max(0, math.floor(max_distance_m / step_m + 1e-9)))
    actions = [turn] * turns
    actions.extend([FORWARD] * steps)
    return actions


def cap_forward_actions(actions: Sequence[int], limit: int = MAX_FORWARD_STEPS) -> list[int]:
    """一个 worker turn 最多前进约 1 米，转角全部保留。"""

    kept: list[int] = []
    forwards = 0
    for action in actions:
        if int(action) == FORWARD:
            if forwards >= limit:
                break
            forwards += 1
        kept.append(int(action))
    return kept


def forced_turn_actions(turn_deg: float = 15.0) -> list[int]:
    """连续失败后先左转约 90 度，再重新问模型。"""

    turns = max(1, int(round(90.0 / turn_deg)))
    return [LEFT] * turns
