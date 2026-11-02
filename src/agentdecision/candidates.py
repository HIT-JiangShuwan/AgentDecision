"""把 CWP 热图或 cwp_candidates 元组收成稳定的可行性点清单。"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

from .schema import (
    DIST_STEP_M,
    MAX_CWP_PREDICTIONS,
    NUM_ANGLES,
    NUM_DIST,
    FeasibilityPoint,
)

# utils.nms 的 sigma=(7.0, 5.0)：第 0 维是距离列，第 1 维是角度行。
_NMS_SIGMA_DIST = 7.0
_NMS_SIGMA_ANGLE = 5.0


def points_from_heatmap(logits: list[list[float]]) -> list[FeasibilityPoint]:
    """复现 feasibility_demo.cwp_candidates：softmax、角度环绕、NMS、最多 5 个峰。"""

    if len(logits) != NUM_ANGLES or any(len(row) != NUM_DIST for row in logits):
        raise ValueError(f"heatmap 必须是 {NUM_ANGLES}×{NUM_DIST} 的 CWP logits")
    flat = [float(value) for row in logits for value in row]
    probs = _softmax(flat)
    grid = [probs[i * NUM_DIST : (i + 1) * NUM_DIST] for i in range(NUM_ANGLES)]
    wrapped = [grid[-1]] + grid + [grid[0]]
    peaks = _nms(wrapped, MAX_CWP_PREDICTIONS, _NMS_SIGMA_DIST, _NMS_SIGMA_ANGLE)
    found: list[tuple[int, int, float]] = []
    for angle_idx, row in enumerate(peaks[1:-1]):
        for dist_idx, score in enumerate(row):
            if score > 0:
                found.append((angle_idx, dist_idx, float(score)))
    return [_from_bins(index, angle_idx, dist_idx, score) for index, (angle_idx, dist_idx, score) in enumerate(found)]


def coerce_points(points: list[Any]) -> list[FeasibilityPoint]:
    """接受 FeasibilityPoint、cwp_candidates 的 (distance, angle, score)，或同名字典。"""

    converted: list[FeasibilityPoint] = []
    for index, item in enumerate(points):
        if isinstance(item, FeasibilityPoint):
            converted.append(item)
            continue
        if isinstance(item, dict):
            converted.append(_from_mapping(index, item))
            continue
        if isinstance(item, (tuple, list)) and len(item) >= 3:
            converted.append(_from_tuple(index, item))
            continue
        raise ValueError(f"无法识别的可行性点: {item!r}")
    return [_reindex(index, point) for index, point in enumerate(converted)]


def body_to_world(
    position: tuple[float, float, float],
    forward: tuple[float, float, float],
    forward_m: float,
    left_m: float,
) -> tuple[float, float, float]:
    """机体系前向/左侧转到世界坐标。左侧与 feasibility_demo._body_components 互逆。"""

    hx, _hy, hz = forward
    norm = math.hypot(hx, hz) or 1.0
    hx, hz = hx / norm, hz / norm
    # np.cross([0, 1, 0], heading) = (hz, 0, -hx)
    lx, lz = hz, -hx
    return (
        position[0] + forward_m * hx + left_m * lx,
        position[1],
        position[2] + forward_m * hz + left_m * lz,
    )


def _from_bins(index: int, angle_idx: int, dist_idx: int, score: float) -> FeasibilityPoint:
    distance = (dist_idx + 1) * DIST_STEP_M
    angle = (2 * math.pi) - (angle_idx / NUM_ANGLES) * (2 * math.pi)
    return FeasibilityPoint(
        index=index,
        distance_m=distance,
        angle_ccw_rad=angle,
        forward_m=_snap(distance * math.cos(angle)),
        left_m=_snap(distance * math.sin(angle)),
        score=score,
        angle_idx=angle_idx,
        dist_idx=dist_idx,
        view_idx=view_index(angle_idx),
    )


def _from_tuple(index: int, item: tuple | list) -> FeasibilityPoint:
    distance, angle, score = float(item[0]), float(item[1]), float(item[2])
    return _from_polar(index, distance, angle, score)


def _from_mapping(index: int, item: dict[str, Any]) -> FeasibilityPoint:
    if "angle_idx" in item and "dist_idx" in item:
        return _from_bins(
            int(item.get("index", index)),
            int(item["angle_idx"]),
            int(item["dist_idx"]),
            float(item.get("score", item.get("s", 0.0))),
        )
    distance = float(item.get("distance_m", item.get("d")))
    angle = float(item.get("angle_ccw_rad", item.get("angle")))
    score = float(item.get("score", item.get("s", 0.0)))
    return _from_polar(int(item.get("index", index)), distance, angle, score)


def _from_polar(index: int, distance: float, angle: float, score: float) -> FeasibilityPoint:
    dist_idx = max(0, min(NUM_DIST - 1, int(round(distance / DIST_STEP_M)) - 1))
    angle_idx = angle_to_index(angle)
    point = _from_bins(index, angle_idx, dist_idx, score)
    # 保留调用方给出的连续距离和角度；bin 只用于 view / 几何索引。
    return FeasibilityPoint(
        index=point.index,
        distance_m=distance,
        angle_ccw_rad=angle,
        forward_m=_snap(distance * math.cos(angle)),
        left_m=_snap(distance * math.sin(angle)),
        score=score,
        angle_idx=angle_idx,
        dist_idx=dist_idx,
        view_idx=point.view_idx,
    )


def _reindex(index: int, point: FeasibilityPoint) -> FeasibilityPoint:
    if point.index == index:
        return point
    return FeasibilityPoint(
        index=index,
        distance_m=point.distance_m,
        angle_ccw_rad=point.angle_ccw_rad,
        forward_m=point.forward_m,
        left_m=point.left_m,
        score=point.score,
        angle_idx=point.angle_idx,
        dist_idx=point.dist_idx,
        view_idx=point.view_idx,
    )


def view_index(angle_idx: int) -> int:
    """Policy_ViewSelection_CMA 在推理时用的 12 视图下标。"""

    image = 12 - ((int(angle_idx) + 5) // 10)
    return 0 if image == 12 else int(image)


def angle_to_index(angle: float) -> int:
    wrapped = float(angle) % (2 * math.pi)
    if wrapped == 0:
        return 0
    return int(round((1 - wrapped / (2 * math.pi)) * NUM_ANGLES)) % NUM_ANGLES


def _snap(value: float) -> float:
    value = float(value)
    if abs(value) < 1e-9:
        return 0.0
    return value


def _softmax(values: list[float]) -> list[float]:
    peak = max(values)
    weights = [math.exp(value - peak) for value in values]
    total = sum(weights) or 1.0
    return [weight / total for weight in weights]


def _nms(
    grid: list[list[float]],
    max_predictions: int,
    sigma_dist: float,
    sigma_angle: float,
) -> list[list[float]]:
    """与 waypoint_prediction.utils.nms 相同的贪心窗口抑制。有 torch 时走仓库实现。"""

    repo = _repo_nms(grid, max_predictions, sigma_dist, sigma_angle)
    if repo is not None:
        return repo
    height = len(grid)
    width = len(grid[0])
    output = [[0.0 for _ in range(width)] for _ in range(height)]
    suppressed = [[False for _ in range(width)] for _ in range(height)]
    for _ in range(max_predictions):
        best: tuple[int, int] | None = None
        best_val = -1.0
        for y in range(height):
            row = grid[y]
            dead = suppressed[y]
            for x in range(width):
                if dead[x]:
                    continue
                value = row[x]
                if value > best_val:
                    best_val = value
                    best = (y, x)
        if best is None or best_val <= 0:
            break
        y, x = best
        output[y][x] = grid[y][x]
        for yy in range(height):
            y_diff = abs(yy - y)
            if y_diff > sigma_angle:
                continue
            for xx in range(width):
                delta = xx - x
                circular = min(abs(delta), abs(delta + width), abs(delta - width))
                if circular <= sigma_dist:
                    suppressed[yy][xx] = True
    return output


def _repo_nms(
    grid: list[list[float]],
    max_predictions: int,
    sigma_dist: float,
    sigma_angle: float,
) -> list[list[float]] | None:
    try:
        import torch
    except Exception:
        return None
    root = Path(os.environ.get("CWP_ROOT", "/data/yinxin/temp/Discrete-Continuous-VLN"))
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    try:
        from waypoint_prediction.utils import nms as repo_nms
    except Exception:
        return None
    tensor = torch.tensor(grid, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    peaks = repo_nms(tensor, max_predictions=max_predictions, sigma=(sigma_dist, sigma_angle))
    return peaks.squeeze(0).squeeze(0).tolist()
