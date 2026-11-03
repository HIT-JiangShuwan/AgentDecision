"""ERP 深度到机体系代价图 / 近似 TSDF。没有深度时返回 None，调用方照常出轨迹。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .traj_schema import (
    CLEARANCE_TRUNC_M,
    MAP_RESOLUTION_M,
    MAP_X_MAX,
    MAP_X_MIN,
    MAP_Y_MAX,
    MAP_Y_MIN,
    OBSTACLE_Z_MAX,
    OBSTACLE_Z_MIN,
    SENSOR_HEIGHT_M,
)


@dataclass
class EgoMap:
    """前向偏置的局部占据。clearance 单位米，占据格为 0，空旷处截断到 CLEARANCE_TRUNC_M。"""

    resolution: float
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    occupancy: np.ndarray
    clearance: np.ndarray

    def index(self, x: float, y: float) -> tuple[int, int] | None:
        if not (self.x_min <= x < self.x_max and self.y_min <= y < self.y_max):
            return None
        row = int(math.floor((x - self.x_min) / self.resolution))
        col = int(math.floor((y - self.y_min) / self.resolution))
        row = min(row, self.occupancy.shape[0] - 1)
        col = min(col, self.occupancy.shape[1] - 1)
        return row, col

    def sample_occupancy(self, x: float, y: float) -> float:
        slot = self.index(x, y)
        if slot is None:
            return 1.0
        return float(self.occupancy[slot])

    def sample_clearance(self, x: float, y: float) -> float:
        slot = self.index(x, y)
        if slot is None:
            return 0.0
        return float(self.clearance[slot])


def depth_to_points(
    depth: np.ndarray,
    *,
    sensor_height: float = SENSOR_HEIGHT_M,
    stride: int = 2,
    min_depth: float = 0.05,
    max_depth: float = 8.0,
) -> np.ndarray:
    """ERP 深度（米）投到机体系。x 前、y 左、z 上；相机在 (0, 0, sensor_height)。"""

    grid = np.asarray(depth, dtype=np.float64)
    if grid.ndim == 3:
        grid = grid[..., 0]
    if grid.ndim != 2:
        raise ValueError("depth 必须是 HxW")
    height, width = grid.shape
    step = max(1, int(stride))
    rows = np.arange(0, height, step)
    cols = np.arange(0, width, step)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    sampled = grid[rr, cc]
    valid = np.isfinite(sampled) & (sampled > min_depth) & (sampled < max_depth)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float64)
    lon = (cc + 0.5) / width * (2.0 * np.pi) - np.pi
    lat = (np.pi / 2.0) - (rr + 0.5) / height * np.pi
    cos_lat = np.cos(lat)
    forward = sampled * cos_lat * np.cos(lon)
    left = -sampled * cos_lat * np.sin(lon)
    up = sensor_height + sampled * np.sin(lat)
    points = np.stack([forward, left, up], axis=-1)
    return points[valid]


def points_to_ego_map(
    points: np.ndarray,
    *,
    resolution: float = MAP_RESOLUTION_M,
    trunc: float = CLEARANCE_TRUNC_M,
) -> EgoMap:
    """把障碍点栅格化，再用到最近占据格的距离当作截断清距。"""

    rows = max(1, int(math.ceil((MAP_X_MAX - MAP_X_MIN) / resolution)))
    cols = max(1, int(math.ceil((MAP_Y_MAX - MAP_Y_MIN) / resolution)))
    occupancy = np.zeros((rows, cols), dtype=np.float32)
    cloud = np.asarray(points, dtype=np.float64)
    if cloud.size:
        band = cloud[
            (cloud[:, 2] >= OBSTACLE_Z_MIN)
            & (cloud[:, 2] <= OBSTACLE_Z_MAX)
            & (cloud[:, 0] >= MAP_X_MIN)
            & (cloud[:, 0] < MAP_X_MAX)
            & (cloud[:, 1] >= MAP_Y_MIN)
            & (cloud[:, 1] < MAP_Y_MAX)
        ]
        if len(band):
            row = np.floor((band[:, 0] - MAP_X_MIN) / resolution).astype(np.int32)
            col = np.floor((band[:, 1] - MAP_Y_MIN) / resolution).astype(np.int32)
            row = np.clip(row, 0, rows - 1)
            col = np.clip(col, 0, cols - 1)
            occupancy[row, col] = 1.0
    clearance = _clearance_from_occupancy(occupancy, resolution, trunc)
    return EgoMap(
        resolution=resolution,
        x_min=MAP_X_MIN,
        x_max=MAP_X_MIN + rows * resolution,
        y_min=MAP_Y_MIN,
        y_max=MAP_Y_MIN + cols * resolution,
        occupancy=occupancy,
        clearance=clearance,
    )


def depth_to_ego_map(depth: np.ndarray | None, *, stride: int = 2) -> EgoMap | None:
    """深度缺失或全无有效值时返回 None，不伪造障碍。"""

    if depth is None:
        return None
    grid = np.asarray(depth)
    if grid.size == 0 or not np.isfinite(grid).any():
        return None
    if float(np.nanmax(grid)) <= 0:
        return None
    points = depth_to_points(grid, stride=stride)
    if len(points) == 0:
        return None
    return points_to_ego_map(points)


def rasterize_clearance(ego: EgoMap | None, height: int, width: int) -> np.ndarray:
    """把清距归一化到 [0, 1] 的固定栅格。没有地图时全 0，网络的地图分支等价于关闭。"""

    if ego is None:
        return np.zeros((height, width), dtype=np.float32)
    values = np.clip(ego.clearance / CLEARANCE_TRUNC_M, 0.0, 1.0).astype(np.float32)
    return _resize_nearest(values, height, width)


def render_box_depth(
    boxes: list[tuple[float, float, float, float, float, float]],
    *,
    height: int,
    width: int,
    sensor_height: float = SENSOR_HEIGHT_M,
    default_depth: float = 6.0,
    max_depth: float = 8.0,
) -> np.ndarray:
    """轴对齐盒子 (x0, x1, y0, y1, z0, z1) 的 ERP 深度，供合成数据和单测。"""

    rows = np.arange(height, dtype=np.float64)[:, None]
    cols = np.arange(width, dtype=np.float64)[None, :]
    lon = (cols + 0.5) / width * (2.0 * np.pi) - np.pi
    lat = (np.pi / 2.0) - (rows + 0.5) / height * np.pi
    direction_x = np.cos(lat) * np.cos(lon)
    direction_y = -np.cos(lat) * np.sin(lon)
    direction_z = np.sin(lat)
    origin = (0.0, 0.0, float(sensor_height))
    depth = np.full((height, width), float(default_depth), dtype=np.float32)
    for box in boxes:
        hit = _ray_aabb(origin, direction_x, direction_y, direction_z, box, max_depth=max_depth)
        depth = np.minimum(depth, hit)
    return depth


def _ray_aabb(
    origin: tuple[float, float, float],
    direction_x: np.ndarray,
    direction_y: np.ndarray,
    direction_z: np.ndarray,
    box: tuple[float, float, float, float, float, float],
    *,
    max_depth: float,
) -> np.ndarray:
    bounds_min = (box[0], box[2], box[4])
    bounds_max = (box[1], box[3], box[5])
    directions = (direction_x, direction_y, direction_z)
    near = np.full(direction_x.shape, 0.05, dtype=np.float64)
    far = np.full(direction_x.shape, max_depth, dtype=np.float64)
    miss = np.zeros(direction_x.shape, dtype=bool)
    for axis, direction in enumerate(directions):
        lower = bounds_min[axis]
        upper = bounds_max[axis]
        parallel = np.abs(direction) < 1e-8
        inverse = np.divide(1.0, direction, out=np.ones_like(direction), where=~parallel)
        start = (lower - origin[axis]) * inverse
        end = (upper - origin[axis]) * inverse
        slab_near = np.minimum(start, end)
        slab_far = np.maximum(start, end)
        near = np.maximum(near, np.where(parallel, near, slab_near))
        far = np.minimum(far, np.where(parallel, far, slab_far))
        outside = parallel & ((origin[axis] < lower) | (origin[axis] > upper))
        miss |= outside
    hit = (~miss) & (far >= near)
    values = np.where(hit, near, np.inf)
    return values.astype(np.float32)


def _clearance_from_occupancy(occupancy: np.ndarray, resolution: float, trunc: float) -> np.ndarray:
    occupied = np.argwhere(occupancy > 0.5)
    if len(occupied) == 0:
        return np.full(occupancy.shape, trunc, dtype=np.float32)
    rows, cols = occupancy.shape
    grid_rows, grid_cols = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    cells = np.stack([grid_rows.reshape(-1), grid_cols.reshape(-1)], axis=1).astype(np.float32)
    obstacles = occupied.astype(np.float32)
    nearest = np.full(cells.shape[0], 1e6, dtype=np.float32)
    chunk = 512
    for start in range(0, len(obstacles), chunk):
        delta = cells[:, None, :] - obstacles[None, start : start + chunk, :]
        distance = np.sqrt(np.square(delta).sum(axis=-1)).min(axis=1)
        nearest = np.minimum(nearest, distance)
    clearance = nearest.reshape(rows, cols) * float(resolution)
    clearance = np.minimum(clearance, trunc)
    clearance[occupancy > 0.5] = 0.0
    return clearance.astype(np.float32)


def _resize_nearest(image: np.ndarray, height: int, width: int) -> np.ndarray:
    if image.shape == (height, width):
        return image.astype(np.float32)
    rows = np.linspace(0, image.shape[0] - 1, height).astype(np.int32)
    cols = np.linspace(0, image.shape[1] - 1, width).astype(np.int32)
    return image[rows][:, cols].astype(np.float32)
