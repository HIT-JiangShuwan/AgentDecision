"""把一次决策前的 Habitat 状态存下来，分支从这里恢复。

success 和 SPL 用自己累计的路径长度和测地距离，不读 env.get_metrics()。
set_agent_state 会打乱 Habitat 内部的 measure。
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

SUCCESS_M = 3.0
SAME_FLOOR_M = 1.0
NE_BONUS_FAR_M = 12.0
STEP_FREE_STEPS = 350


def capture(sim: Any, memory: Any, *, path_length_m: float, steps: int, decisions: int, geo_start: float) -> dict[str, Any]:
    state = sim.get_agent_state()
    rotation = state.rotation
    return {
        "position": [float(state.position[0]), float(state.position[1]), float(state.position[2])],
        "rotation": [float(rotation.w), float(rotation.x), float(rotation.y), float(rotation.z)],
        "durable": json.loads(json.dumps(memory.durable)),
        "path_length_m": float(path_length_m),
        "steps": int(steps),
        "decisions": int(decisions),
        "geo_start": float(geo_start),
    }


def restore(sim: Any, memory: Any, snap: dict[str, Any]) -> None:
    import quaternion

    weights = [float(value) for value in snap["rotation"]]
    quat = quaternion.quaternion(*weights)
    sim.set_agent_state(np.asarray(snap["position"], dtype=np.float32), quat)
    memory.durable = json.loads(json.dumps(snap["durable"]))
    memory.working = {}
    memory.save()


def navigation_outcome(
    *,
    called_stop: bool,
    geo_end_m: float,
    geo_start_m: float,
    path_length_m: float,
    height_delta_m: float,
    success_m: float = SUCCESS_M,
    same_floor_m: float = SAME_FLOOR_M,
) -> dict[str, float]:
    success = float(
        called_stop and geo_end_m <= success_m and abs(height_delta_m) <= same_floor_m
    )
    optimal = max(float(geo_start_m), 1e-6)
    spl = success * optimal / max(float(path_length_m), optimal)
    return {"success": success, "spl": spl}


def ne_bonus(geo_end_m: float) -> float:
    """0.1 米以内给满分。0.1 到 12 米线性下降，覆盖 official-003 失败主体。"""

    distance = float(geo_end_m)
    if distance <= 0.1:
        return 1.0
    if distance >= NE_BONUS_FAR_M:
        return 0.0
    return (NE_BONUS_FAR_M - distance) / (NE_BONUS_FAR_M - 0.1)


def ne_penalty(geo_end_m: float) -> float:
    """5 米以内不罚。之后每 0.5 米升一档，三角数累加，封顶 0.80。"""

    if geo_end_m <= 5.0:
        return 0.0
    level = math.ceil((float(geo_end_m) - 5.0) / 0.5)
    return min(0.80, 0.01 * level * (level + 1) / 2)


def step_penalty(steps: int) -> float:
    """350 步以内不罚。之后每 50 步升一档。1m 截断下成功轨迹很少超过这个长度。"""

    if steps <= STEP_FREE_STEPS:
        return 0.0
    level = math.ceil((int(steps) - STEP_FREE_STEPS) / 50)
    return 0.02 * level * (level + 1) / 2


def branch_reward(
    *,
    success: float,
    spl: float,
    geo_end_m: float,
    steps: int,
    called_stop: bool | None = None,
    geo_anchor_m: float | None = None,
) -> float:
    """成功为主。失败用 12m 内的 NE 和锚点后的测地下降拉开差距。"""

    reward = (
        1.5 * float(success)
        + 0.5 * float(spl)
        + ne_bonus(geo_end_m)
        - ne_penalty(geo_end_m)
        - step_penalty(steps)
    )
    if called_stop is not None:
        stopped = bool(called_stop)
        if geo_end_m <= SUCCESS_M and not stopped:
            reward -= 0.4
        elif stopped and geo_end_m > SUCCESS_M:
            reward -= 0.15
    if geo_anchor_m is not None:
        drop = float(geo_anchor_m) - float(geo_end_m)
        reward += 0.08 * max(-2.0, min(drop, 6.0))
    return reward
