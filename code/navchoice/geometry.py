"""栅格几何工具：位姿变换、极坐标分箱、DDA 射线与 BFS 测地距离。

约定
----
* 世界坐标系为右手系俯视图：x 向右，y 向上，角度 θ 以 x 轴正方向为 0，
  逆时针为正（单位：弧度）。
* 栅格分辨率 ``res``（默认 0.10 m），格心世界坐标为 ``(c+0.5)*res, (r+0.5)*res``。
* 机体坐标系：前向 ``(cosθ, sinθ)``，左向 ``(-sinθ, cosθ)``；
  相对方位 Δ∈[-180°,180°)，逆时针为正。
"""

from __future__ import annotations

import numpy as np

from .config import CwpCfg


def wrap_pi(a: np.ndarray | float) -> np.ndarray | float:
    """把角度（弧度）归一到 [-π, π)。"""
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi if not np.isscalar(a) else (
        (float(a) + np.pi) % (2.0 * np.pi) - np.pi
    )


def wrap_deg(a: np.ndarray | float) -> np.ndarray | float:
    """把角度（度）归一到 [-180, 180)。"""
    return (np.asarray(a) + 180.0) % 360.0 - 180.0 if not np.isscalar(a) else (
        (float(a) + 180.0) % 360.0 - 180.0
    )


def forward_left(theta: float) -> tuple[float, float, float, float]:
    """返回机体前向与左向单位向量 ``(fx, fy, lx, ly)``。"""
    return float(np.cos(theta)), float(np.sin(theta)), float(-np.sin(theta)), float(np.cos(theta))


def body_to_world(
    x: float, y: float, theta: float, fwd: float, left: float
) -> tuple[float, float]:
    """机体系 (前向, 左向) 偏移动到世界坐标。"""
    fx, fy, lx, ly = forward_left(theta)
    return x + fwd * fx + left * lx, y + fwd * fy + left * ly


def world_to_body(
    x: float, y: float, theta: float, px: float, py: float
) -> tuple[float, float]:
    """世界坐标点相对位姿的机体系 (前向, 左向) 偏移动。"""
    fx, fy, lx, ly = forward_left(theta)
    dx, dy = px - x, py - y
    return float(dx * fx + dy * fy), float(dx * lx + dy * ly)


def polar_from_world(
    x: float, y: float, theta: float, px: float, py: float
) -> tuple[float, float]:
    """返回点 (px,py) 相对位姿的极坐标 ``(距离, 相对方位角/度)``。"""
    fwd, left = world_to_body(x, y, theta, px, py)
    return float(np.hypot(fwd, left)), float(np.degrees(np.arctan2(left, fwd)))


def world_to_cell(x: float, y: float, res: float) -> tuple[int, int]:
    """世界坐标 -> 栅格 ``(row, col)``（四舍五入到最近格心）。"""
    return int(np.floor(y / res)), int(np.floor(x / res))


def cell_center(row: int, col: int, res: float) -> tuple[float, float]:
    """栅格 ``(row, col)`` -> 格心世界坐标。"""
    return float((col + 0.5) * res), float((row + 0.5) * res)


def heading_bin_index(rel_deg: np.ndarray | float, cfg: CwpCfg) -> np.ndarray | int:
    """相对方位角（度）-> 120 个方位 bin 的索引（0 对应 -180°）。"""
    idx = np.floor((wrap_deg(rel_deg) + 180.0) / cfg.az_bin_deg).astype(np.int32)
    return np.clip(idx, 0, cfg.n_az_bins - 1)


def dist_bin_index(dist_m: np.ndarray | float, cfg: CwpCfg) -> np.ndarray | int:
    """距离（米）-> 12 个距离 bin 的索引（bin k 对应 (k+1)×0.25 m）。"""
    idx = np.rint(np.asarray(dist_m) / cfg.dist_step).astype(np.int32) - 1
    return np.clip(idx, 0, cfg.n_dist_bins - 1)


def dist_bin_center(k: int, cfg: CwpCfg) -> float:
    """距离 bin k 的中心距离：(k+1)×0.25 m。"""
    return float((k + 1) * cfg.dist_step)


def panorama_angles(n_rays: int, theta: float) -> np.ndarray:
    """返回 360° 全景每条射线的世界方位角（射线中心 -180° 起，1° 间隔）。"""
    rel = -np.pi + (np.arange(n_rays, dtype=np.float64) + 0.5) * (2.0 * np.pi / n_rays)
    return rel + theta


def cast_panorama(
    occ: np.ndarray,
    sem: np.ndarray,
    x: float,
    y: float,
    theta: float,
    res: float,
    n_rays: int = 360,
    max_range: float = 4.0,
    step: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """向量化射线投射得到 360° 深度全景与首个命中语义类别。

    Args:
        occ: 占用栅格 ``(H, W)`` 布尔数组，True 表示障碍。
        sem: 语义栅格 ``(H, W)`` int8，0=地板、1=墙、≥2=地标/障碍类别。
        x, y, theta: 世界位姿（米 / 弧度）。
        res: 栅格分辨率（米）。
        n_rays: 射线数（360 条，1°/条）。
        max_range: 最大测距（米）。
        step: 沿射线采样步长（米）。

    Returns:
        ``(depth, cls)``：``depth[i]`` 为相对方位 -180°+(i+0.5)° 的最近表面距离，
        未命中的射线距离记为 ``max_range`` 且类别为 0。
    """
    hy, wx = occ.shape
    ang = panorama_angles(n_rays, theta)
    cos_a = np.cos(ang).astype(np.float32)[:, None]
    sin_a = np.sin(ang).astype(np.float32)[:, None]
    n_steps = int(max_range / step) + 1
    t = (np.arange(n_steps, dtype=np.float32) * step)[None, :]
    xs = x + cos_a * t
    ys = y + sin_a * t
    cc = np.clip((xs / res).astype(np.int32), 0, wx - 1)
    rr = np.clip((ys / res).astype(np.int32), 0, hy - 1)
    hit = occ[rr, cc]
    has_hit = hit.any(axis=1)
    first = np.argmax(hit, axis=1)
    depth = first.astype(np.float32) * step
    depth[~has_hit] = max_range
    cls = np.where(has_hit, sem[rr[np.arange(n_rays), first], cc[np.arange(n_rays), first]], 0)
    return depth.astype(np.float32), cls.astype(np.int8)


def cast_single_ray(
    occ: np.ndarray,
    x: float,
    y: float,
    theta: float,
    res: float,
    max_range: float,
    step: float = 0.05,
) -> tuple[float, float]:
    """单条射线投射，返回 ``(距离, 世界横坐标, 世界纵坐标)`` 的最近命中距离。"""
    depth, _ = cast_panorama(occ, occ.astype(np.int8), x, y, theta, res, 1, max_range, step)
    return float(depth[0]), 0.0, 0.0


def pano_lookup(depth: np.ndarray, rel_deg: np.ndarray) -> np.ndarray:
    """按相对方位角（度）查询 1° 全景深度（最近射线）。"""
    n = depth.shape[0]
    idx = np.rint((wrap_deg(rel_deg) + 180.0) / (360.0 / n) - 0.5).astype(np.int32)
    return depth[np.clip(idx, 0, n - 1)]


def bfs_geodesic(
    occ: np.ndarray, goal_rc: tuple[int, int], res: float
) -> np.ndarray:
    """在自由栅格上从目标格做 4 邻域 BFS，返回测地距离场（米，-1 为不可达）。

    采用 numpy 波前扩展实现，避免纯 Python 逐格循环；一次 BFS 覆盖整个场景。
    """
    hy, wx = occ.shape
    free = ~occ
    dist = np.full((hy, wx), -1, dtype=np.int32)
    gr, gc = int(goal_rc[0]), int(goal_rc[1])
    if not free[gr, gc]:
        # 目标格被占用时退化为最近的自由格
        fr, fc = np.nonzero(free)
        if fr.size == 0:
            return dist.astype(np.float32) * res
        j = int(np.argmin((fr - gr) ** 2 + (fc - gc) ** 2))
        gr, gc = int(fr[j]), int(fc[j])
    frontier = np.zeros((hy, wx), dtype=bool)
    frontier[gr, gc] = True
    dist[gr, gc] = 0
    d = 0
    while True:
        nb = np.zeros_like(frontier)
        nb[1:, :] |= frontier[:-1, :]
        nb[:-1, :] |= frontier[1:, :]
        nb[:, 1:] |= frontier[:, :-1]
        nb[:, :-1] |= frontier[:, 1:]
        nb &= free
        nb &= dist < 0
        if not nb.any():
            break
        d += 1
        dist[nb] = d
        frontier = nb
    out = dist.astype(np.float32) * res
    out[dist < 0] = -1.0
    return out


def geodesic_path(
    field: np.ndarray, start_rc: tuple[int, int]
) -> list[tuple[int, int]]:
    """从测地距离场中按 8 邻域梯度下降抽取一条从起点到目标的栅格路径。"""
    hy, wx = field.shape
    r, c = int(start_rc[0]), int(start_rc[1])
    path = [(r, c)]
    if field[r, c] < 0:
        return path
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    for _ in range(4 * (hy + wx)):
        best = None
        best_val = field[r, c]
        if best_val <= 0:
            break
        for dr, dc in offsets:
            rr, cc = r + dr, c + dc
            if 0 <= rr < hy and 0 <= cc < wx:
                val = field[rr, cc]
                if 0 <= val < best_val:
                    best_val = val
                    best = (rr, cc)
        if best is None:
            break
        r, c = best
        path.append((r, c))
    return path


def resample_path_world(path_rc: list[tuple[int, int]], res: float) -> np.ndarray:
    """栅格路径 -> 世界坐标点列 ``(N,2)``。"""
    arr = np.asarray(path_rc, dtype=np.float64)
    xs = (arr[:, 1] + 0.5) * res
    ys = (arr[:, 0] + 0.5) * res
    return np.stack([xs, ys], axis=1)


def path_length(points: np.ndarray) -> float:
    """折线长度（米）。"""
    if points.shape[0] < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
