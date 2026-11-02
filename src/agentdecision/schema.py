"""观测、可行性点与选点结果。字段对齐 CWP 峰值和 Jev choice。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# Discrete-Continuous-VLN waypoint heatmap（Policy_ViewSelection / TRM_net）。
NUM_ANGLES = 120
NUM_DIST = 12
DIST_STEP_M = 0.25
MAX_CWP_PREDICTIONS = 5
# 送进 Intern-Decision 的选项上限。checkpoint 允许 62 个符号，这里更紧。
MAX_CHOICE_OPTIONS = 16
MAX_SELECT_ATTEMPTS = 2
MAX_FEASIBILITY_ATTEMPTS = 2

MAX_INSTRUCTION_CHARS = 280
MAX_SCENE_CHARS = 240
MAX_SKILL_CHARS = 320
MAX_STORED_SELECTED = 24
MAX_STORED_FAILURES = 8
MAX_PROMPT_SELECTED = 24
MAX_PROMPT_AVOID = 4
AVOID_ANGLE_DEG = 25.0


@dataclass(frozen=True)
class FeasibilityPoint:
    """一个 CWP 峰值。角度为相对机头的逆时针弧度，与 cwp_candidates 一致。"""

    index: int
    distance_m: float
    angle_ccw_rad: float
    forward_m: float
    left_m: float
    score: float
    angle_idx: int
    dist_idx: int
    view_idx: int

    def compact(self) -> dict[str, float | int]:
        return {
            "i": self.index,
            "d": round(self.distance_m, 2),
            "deg": round(_deg(self.angle_ccw_rad), 1),
            "f": round(self.forward_m, 2),
            "l": round(self.left_m, 2),
            "s": round(self.score, 4),
            "v": self.view_idx,
        }


@dataclass
class Observation:
    """一步导航观测。points / heatmap 来自已有 CWP 输出时不再跑几何模型。"""

    episode_id: str
    instruction: str
    step_id: int | None = None
    rgb_path: str | None = None
    position: tuple[float, float, float] | None = None
    forward: tuple[float, float, float] | None = None
    points: list[Any] | None = None
    heatmap: list[list[float]] | None = None
    depth_views: Any = None
    scene_id: str | None = None
    prefer_stop: bool = False
    image_shm: dict[str, Any] | None = None


@dataclass(frozen=True)
class TurnRecord:
    name: str
    attempts: int


@dataclass(frozen=True)
class WaypointDecision:
    episode_id: str
    step_id: int
    stop: bool
    index: int | None
    distance_m: float | None
    angle_ccw_rad: float | None
    forward_m: float | None
    left_m: float | None
    world: tuple[float, float, float] | None
    confidence: float
    probabilities: dict[str, float]
    explanation: str
    phase: str
    source: str
    fallback: bool
    prompt_chars: int
    jev_model: str
    turns: tuple[TurnRecord, ...] = field(default_factory=tuple)
    hold: bool = False
    clause: str = "continue"


def _deg(angle_rad: float) -> float:
    import math

    return math.degrees(angle_rad) % 360.0
