"""PolarNav-Sim 仿真环境：VLN-CE 动作空间、碰撞、500 步上限、BFS 测地距离。

环境只负责“世界状态 + 观测 + 执行”，不包含决策逻辑；候选路点（CWP）与决策器
（Jev）在策略层调用本环境提供的观测接口。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import Config
from .executor import ExecResult, execute_peak, turn_left
from .geometry import bfs_geodesic, cast_panorama, world_to_cell
from .render import front_rgb_feature
from .scenes import Scene

#: 测地距离场缓存（键 = 场景号 + 目标格坐标；同进程内复用，避免重复 BFS）
_GEODESIC_CACHE: dict[tuple[int, int, int], np.ndarray] = {}
_GEODESIC_CACHE_MAX: int = 256


@dataclass(frozen=True)
class Observation:
    """一个时刻的观测（对应 12 视角 RGB-D 的压缩表示）。"""

    pose: tuple[float, float, float]
    pano_depth: np.ndarray
    pano_cls: np.ndarray
    front_feat: np.ndarray

    @property
    def x(self) -> float:
        """世界横坐标。"""
        return self.pose[0]

    @property
    def y(self) -> float:
        """世界纵坐标。"""
        return self.pose[1]

    @property
    def theta(self) -> float:
        """世界朝向（弧度）。"""
        return self.pose[2]


@dataclass
class PolarNavSim:
    """一个场景内的连续导航环境实例。"""

    scene: Scene
    cfg: Config
    start_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
    goal_xy: tuple[float, float] = (0.0, 0.0)
    pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
    env_steps: int = 0
    travelled_m: float = 0.0
    collisions: int = 0
    _pano_cache: tuple[float, float, float, np.ndarray, np.ndarray] | None = field(default=None, repr=False)

    # ------------------------------------------------------------------ 生命周期
    def reset(
        self, start_pose: tuple[float, float, float], goal_xy: tuple[float, float]
    ) -> None:
        """重置到新的起点与目标（保留场景与配置）。"""
        self.start_pose = (float(start_pose[0]), float(start_pose[1]), float(start_pose[2]))
        self.goal_xy = (float(goal_xy[0]), float(goal_xy[1]))
        self.pose = self.start_pose
        self.env_steps = 0
        self.travelled_m = 0.0
        self.collisions = 0
        self._pano_cache = None

    # ------------------------------------------------------------------ 观测
    def observe(self) -> Observation:
        """返回当前位姿的观测（深度/语义全景 + 前视 16 维特征）。"""
        x, y, theta = self.pose
        cache = self._pano_cache
        if cache is not None and cache[0] == x and cache[1] == y and cache[2] == theta:
            pano_d, pano_c = cache[3], cache[4]
        else:
            pano_d, pano_c = cast_panorama(
                self.scene.occ,
                self.scene.sem,
                x,
                y,
                theta,
                self.scene.res,
                n_rays=self.cfg.render.n_pano_rays,
                max_range=self.cfg.render.max_range,
                step=self.cfg.render.ray_step,
            )
            self._pano_cache = (x, y, theta, pano_d, pano_c)
        feat = front_rgb_feature(pano_d, pano_c, self.cfg.render)
        return Observation(pose=self.pose, pano_depth=pano_d, pano_cls=pano_c, front_feat=feat)

    @property
    def geodesic_field(self) -> np.ndarray:
        """目标格的 BFS 测地距离场（米），带同进程缓存。"""
        key = (self.scene.scene_id, *world_to_cell(self.goal_xy[0], self.goal_xy[1], self.scene.res))
        field = _GEODESIC_CACHE.get(key)
        if field is None:
            field = bfs_geodesic(
                self.scene.occ, world_to_cell(self.goal_xy[0], self.goal_xy[1], self.scene.res),
                self.scene.res,
            )
            if len(_GEODESIC_CACHE) >= _GEODESIC_CACHE_MAX:
                _GEODESIC_CACHE.pop(next(iter(_GEODESIC_CACHE)))
            _GEODESIC_CACHE[key] = field
        return field

    def geodesic_distance(self, xy: tuple[float, float] | None = None) -> float:
        """任意点到目标的 BFS 测地距离（米，不可达返回 999）。"""
        if xy is None:
            xy = (self.pose[0], self.pose[1])
        r, c = world_to_cell(xy[0], xy[1], self.scene.res)
        field = self.geodesic_field
        if r < 0 or c < 0 or r >= field.shape[0] or c >= field.shape[1] or field[r, c] < 0:
            return 999.0
        return float(field[r, c])

    def success_at(self, xy: tuple[float, float] | None = None) -> bool:
        """是否处于成功半径内（R2R-CE：测地距离 ≤3.0 m）。"""
        return self.geodesic_distance(xy) <= self.cfg.eval.success_radius

    # ------------------------------------------------------------------ 执行
    def execute(self, heading_deg: float, distance_m: float, cap_1m: bool = True) -> ExecResult:
        """执行一个峰值（转向 + 前进），并按动作数累计环境步数。"""
        result = execute_peak(
            self.scene, self.pose, heading_deg, distance_m, self.cfg, cap_1m=cap_1m
        )
        self._apply_result(result)
        return result

    def turn_left_no_model(self, deg: float | None = None) -> int:
        """无模型恢复动作：原地左转（默认 90°），返回动作数。"""
        ec = self.cfg.executor
        angle = ec.recovery_turn_deg if deg is None else deg
        self.pose, n = turn_left(self.scene, self.pose, angle, self.cfg)
        self._pano_cache = None
        self.env_steps += n
        return n

    def turn_left_lookaround(self) -> int:
        """无峰值时的左转 30° 重新观测，返回动作数。"""
        return self.turn_left_no_model(self.cfg.executor.no_peak_turn_deg)

    def _apply_result(self, result: ExecResult) -> None:
        """把执行结果写回环境状态。"""
        self.pose = result.new_pose
        self.env_steps += result.steps
        self.travelled_m += result.moved_m
        self.collisions += int(result.collision)
        self._pano_cache = None
