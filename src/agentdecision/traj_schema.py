"""短曲率轨迹候选。机体系 x 前、y 左，与 CWP 的 forward/left 一致。

指令不进入提案头。本模块只描述几何，不依赖 Jev 或 Habitat。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


# 与 JEV_PANO / PanoVLN 对齐的 ERP 观测尺寸。网络内部会降采样。
ERP_HEIGHT = 640
ERP_WIDTH = 1280
INPUT_HEIGHT = 64
INPUT_WIDTH = 128
MAP_HEIGHT = 32
MAP_WIDTH = 32

DEFAULT_K = 6
MAX_TRAJ_LENGTH_M = 1.5
DEFAULT_HORIZON_M = 1.25
POINT_DS_M = 0.25
MAX_ABS_KAPPA = 1.2
RESIDUAL_LIMIT_M = 0.30
ROBOT_RADIUS_M = 0.10

MAP_RESOLUTION_M = 0.10
MAP_X_MIN = -0.5
MAP_X_MAX = 4.0
MAP_Y_MIN = -2.0
MAP_Y_MAX = 2.0
CLEARANCE_TRUNC_M = 1.0
SENSOR_HEIGHT_M = 1.25

# 障碍点高度带（米，地面为 0，相机在 SENSOR_HEIGHT_M）。
OBSTACLE_Z_MIN = 0.20
OBSTACLE_Z_MAX = 1.80


@dataclass(frozen=True)
class TrajectoryCandidate:
    """一条可执行的短轨迹。pts/yaw 等长，T 即点数。"""

    id: int
    pts: tuple[tuple[float, float], ...]
    yaw: tuple[float, ...]
    kappa: float
    kappa_max: float
    length: float
    clearance_min: float
    score: float
    anchor_index: int = -1

    def __post_init__(self) -> None:
        if len(self.pts) < 2 or len(self.yaw) != len(self.pts):
            raise ValueError("pts/yaw 至少两个点且长度一致")
        for x, y in self.pts:
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("轨迹点必须有限")
        if not math.isfinite(self.length) or self.length < 0:
            raise ValueError("length 非法")

    @property
    def T(self) -> int:
        return len(self.pts)

    def to_dict(self) -> dict[str, Any]:
        clearance = self.clearance_min
        return {
            "id": int(self.id),
            "T": self.T,
            "pts": [[round(float(x), 4), round(float(y), 4)] for x, y in self.pts],
            "yaw": [round(float(value), 4) for value in self.yaw],
            "kappa": round(float(self.kappa), 4),
            "kappa_max": round(float(self.kappa_max), 4),
            "length": round(float(self.length), 4),
            "clearance_min": None if not math.isfinite(clearance) else round(float(clearance), 4),
            "score": round(float(self.score), 4),
            "anchor_index": int(self.anchor_index),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TrajectoryCandidate:
        pts = tuple((float(point[0]), float(point[1])) for point in raw["pts"])
        yaw = tuple(float(value) for value in raw["yaw"])
        clearance = raw.get("clearance_min")
        return cls(
            id=int(raw["id"]),
            pts=pts,
            yaw=yaw,
            kappa=float(raw["kappa"]),
            kappa_max=float(raw.get("kappa_max", abs(float(raw["kappa"])))),
            length=float(raw["length"]),
            clearance_min=math.inf if clearance is None else float(clearance),
            score=float(raw.get("score", 0.0)),
            anchor_index=int(raw.get("anchor_index", -1)),
        )
