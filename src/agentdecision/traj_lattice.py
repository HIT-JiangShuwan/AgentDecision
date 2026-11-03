"""固定曲率原语。几何基线不看图像，只按清距、前向进度和曲率打分，再做角向 NMS。"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

from .candidates import body_to_world
from .traj_map import EgoMap
from .traj_schema import (
    DEFAULT_K,
    MAX_ABS_KAPPA,
    MAX_TRAJ_LENGTH_M,
    POINT_DS_M,
    RESIDUAL_LIMIT_M,
    ROBOT_RADIUS_M,
    TrajectoryCandidate,
)

# 锚点库比最终发出的 K 大。网络在整库上做 WTA，推理再留 top-K。
KAPPAS = (-1.0, -0.6, -0.3, 0.0, 0.3, 0.6, 1.0)
LENGTHS = (0.75, 1.0, 1.25)
# 小曲率之间终点方位角只差约 11°。分得再开，无障碍时凑不满 K=6。
NMS_SEP_RAD = math.radians(9.0)
COLLISION_SAMPLE_M = 0.05


@dataclass(frozen=True)
class Anchor:
    index: int
    kappa: float
    length: float
    pts: tuple[tuple[float, float], ...]
    yaw: tuple[float, ...]


def sample_arc(
    kappa: float,
    length: float,
    ds: float = POINT_DS_M,
) -> tuple[tuple[tuple[float, float], ...], tuple[float, ...]]:
    """常曲率弧。κ>0 向左（+y）。航向从 +x 起，θ = κ s。"""

    if length <= 0 or length > MAX_TRAJ_LENGTH_M + 1e-6:
        raise ValueError(f"弧长超出短轨迹范围: {length}")
    if abs(kappa) > MAX_ABS_KAPPA + 1e-6:
        raise ValueError(f"曲率超出上限: {kappa}")
    steps = max(1, int(round(length / ds)))
    points: list[tuple[float, float]] = []
    yaws: list[float] = []
    for index in range(steps + 1):
        distance = length * index / steps
        yaw = kappa * distance
        if abs(kappa) < 1e-6:
            x, y = distance, 0.0
        else:
            x = math.sin(yaw) / kappa
            y = (1.0 - math.cos(yaw)) / kappa
        points.append((x, y))
        yaws.append(yaw)
    return tuple(points), tuple(yaws)


def build_anchors(
    kappas: Sequence[float] = KAPPAS,
    lengths: Sequence[float] = LENGTHS,
    ds: float = POINT_DS_M,
) -> list[Anchor]:
    anchors: list[Anchor] = []
    for kappa in kappas:
        for length in lengths:
            if abs(kappa) * length > math.pi * 0.55:
                continue
            pts, yaw = sample_arc(float(kappa), float(length), ds)
            anchors.append(Anchor(len(anchors), float(kappa), float(length), pts, yaw))
    if not anchors:
        raise RuntimeError("曲率栅格为空")
    return anchors


def polyline_length(pts: Sequence[tuple[float, float]]) -> float:
    total = 0.0
    for start, end in zip(pts, pts[1:]):
        total += math.hypot(end[0] - start[0], end[1] - start[1])
    return total


def yaws_from_points(pts: Sequence[tuple[float, float]]) -> tuple[float, ...]:
    yaws: list[float] = []
    for index in range(len(pts)):
        if index == 0:
            if len(pts) == 1:
                yaws.append(0.0)
                continue
            dx = pts[1][0] - pts[0][0]
            dy = pts[1][1] - pts[0][1]
        else:
            dx = pts[index][0] - pts[index - 1][0]
            dy = pts[index][1] - pts[index - 1][1]
        if math.hypot(dx, dy) < 1e-8:
            yaws.append(yaws[-1] if yaws else 0.0)
        else:
            yaws.append(math.atan2(dy, dx))
    return tuple(yaws)


def apply_endpoint_residual(
    pts: Sequence[tuple[float, float]],
    residual: tuple[float, float],
    limit: float = RESIDUAL_LIMIT_M,
) -> tuple[tuple[float, float], ...]:
    """终点残差沿弧长比例摊开，起点不动。"""

    dx = max(-limit, min(limit, float(residual[0])))
    dy = max(-limit, min(limit, float(residual[1])))
    last = len(pts) - 1
    if last <= 0:
        return tuple(pts)
    shifted: list[tuple[float, float]] = []
    for index, (x, y) in enumerate(pts):
        scale = index / last
        shifted.append((x + scale * dx, y + scale * dy))
    return tuple(shifted)


def resample_polyline(pts: Sequence[tuple[float, float]], count: int) -> list[tuple[float, float]]:
    if not pts:
        return []
    if len(pts) == 1 or count <= 1:
        return [pts[0]] * max(1, count)
    lengths = [0.0]
    for start, end in zip(pts, pts[1:]):
        lengths.append(lengths[-1] + math.hypot(end[0] - start[0], end[1] - start[1]))
    total = lengths[-1]
    if total < 1e-8:
        return [pts[0]] * count
    sampled: list[tuple[float, float]] = []
    segment = 0
    for index in range(count):
        target = total * (index / (count - 1))
        while segment + 1 < len(lengths) - 1 and lengths[segment + 1] < target:
            segment += 1
        span = lengths[segment + 1] - lengths[segment]
        mix = 0.0 if span < 1e-8 else (target - lengths[segment]) / span
        ax, ay = pts[segment]
        bx, by = pts[segment + 1]
        sampled.append((ax + mix * (bx - ax), ay + mix * (by - ay)))
    return sampled


def path_deviation(gt: Sequence[tuple[float, float]], pred: Sequence[tuple[float, float]]) -> tuple[float, float, float]:
    """返回 (终点 + 0.5 * 均值偏离, 终点 L2, 均值偏离)。"""

    end = math.hypot(gt[-1][0] - pred[-1][0], gt[-1][1] - pred[-1][1])
    left = resample_polyline(gt, 8)
    right = resample_polyline(pred, 8)
    mean = sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(left, right)) / len(left)
    return end + 0.5 * mean, end, mean


def oracle_anchor(gt: Sequence[tuple[float, float]], anchors: Sequence[Anchor]) -> tuple[int, float]:
    """WTA 目标：和局部专家轨迹最贴的锚点。并列时取更小的下标。"""

    best_index = anchors[0].index
    best_cost = math.inf
    for anchor in anchors:
        cost, _end, _mean = path_deviation(gt, anchor.pts)
        if cost < best_cost:
            best_cost = cost
            best_index = anchor.index
    return best_index, best_cost


def residual_target(
    gt: Sequence[tuple[float, float]],
    anchor: Anchor,
    limit: float = RESIDUAL_LIMIT_M,
) -> tuple[float, float]:
    dx = gt[-1][0] - anchor.pts[-1][0]
    dy = gt[-1][1] - anchor.pts[-1][1]
    return max(-limit, min(limit, dx)), max(-limit, min(limit, dy))


def densify_polyline(pts: Sequence[tuple[float, float]], step: float = COLLISION_SAMPLE_M) -> list[tuple[float, float]]:
    """沿折线加密，避免 0.25 m 顶点刚好跳过一格障碍。"""

    if not pts:
        return []
    dense = [pts[0]]
    for start, end in zip(pts, pts[1:]):
        dist = math.hypot(end[0] - start[0], end[1] - start[1])
        pieces = max(1, int(math.ceil(dist / step)))
        for index in range(1, pieces + 1):
            mix = index / pieces
            dense.append((
                start[0] + mix * (end[0] - start[0]),
                start[1] + mix * (end[1] - start[1]),
            ))
    return dense


def clearance_along(ego: EgoMap | None, pts: Sequence[tuple[float, float]]) -> float:
    if ego is None:
        return math.inf
    samples = densify_polyline(pts)
    return min(ego.sample_clearance(x, y) for x, y in samples)


def collision_fraction(ego: EgoMap | None, pts: Sequence[tuple[float, float]]) -> float:
    if ego is None or not pts:
        return 0.0
    samples = densify_polyline(pts)
    hits = sum(1 for x, y in samples if ego.sample_clearance(x, y) < ROBOT_RADIUS_M)
    return hits / len(samples)


def anchor_collision_vector(anchors: Sequence[Anchor], ego: EgoMap | None) -> list[float]:
    return [collision_fraction(ego, anchor.pts) for anchor in anchors]


def candidate_from_anchor(
    anchor: Anchor,
    *,
    score: float,
    residual: tuple[float, float] = (0.0, 0.0),
    ego: EgoMap | None = None,
    new_id: int | None = None,
) -> TrajectoryCandidate:
    pts = apply_endpoint_residual(anchor.pts, residual)
    return TrajectoryCandidate(
        id=anchor.index if new_id is None else int(new_id),
        pts=pts,
        yaw=yaws_from_points(pts),
        kappa=anchor.kappa,
        kappa_max=abs(anchor.kappa),
        length=polyline_length(pts),
        clearance_min=clearance_along(ego, pts),
        score=float(score),
        anchor_index=anchor.index,
    )


def geometric_utility(anchor: Anchor, clearance: float) -> float:
    """无网络时的排序：更空、更靠前、更直。没有地图时清距项为 1。"""

    progress = max(0.0, anchor.pts[-1][0])
    straight = math.exp(-2.0 * abs(anchor.kappa))
    if math.isinf(clearance):
        clear = 1.0
    else:
        clear = max(0.0, min(1.0, clearance))
    return clear * (0.2 + progress) * straight


def _blocked(ego: EgoMap | None, pts: Sequence[tuple[float, float]]) -> bool:
    if ego is None:
        return False
    return clearance_along(ego, pts) < ROBOT_RADIUS_M


def angular_nms(candidates: Sequence[TrajectoryCandidate], k: int, sep_rad: float = NMS_SEP_RAD) -> list[TrajectoryCandidate]:
    """按分数从高到低，终点方位角过近的丢掉。"""

    ordered = sorted(candidates, key=lambda item: item.score, reverse=True)
    kept: list[TrajectoryCandidate] = []
    for candidate in ordered:
        angle = math.atan2(candidate.pts[-1][1], candidate.pts[-1][0])
        too_close = False
        for other in kept:
            other_angle = math.atan2(other.pts[-1][1], other.pts[-1][0])
            if abs(_wrap(angle - other_angle)) < sep_rad:
                too_close = True
                break
        if too_close:
            continue
        kept.append(candidate)
        if len(kept) >= k:
            break
    return [_reindex(index, item) for index, item in enumerate(kept)]


def propose_lattice(
    anchors: Sequence[Anchor],
    ego: EgoMap | None = None,
    k: int = DEFAULT_K,
) -> list[TrajectoryCandidate]:
    """纯几何 top-K。全部被障碍滤掉时返回空列表。"""

    pooled: list[TrajectoryCandidate] = []
    for anchor in anchors:
        if _blocked(ego, anchor.pts):
            continue
        clearance = clearance_along(ego, anchor.pts)
        pooled.append(
            candidate_from_anchor(
                anchor,
                score=geometric_utility(anchor, clearance),
                ego=ego,
            )
        )
    return angular_nms(pooled, k)


def propose_scored(
    anchors: Sequence[Anchor],
    scores: Sequence[float],
    residuals: Sequence[tuple[float, float]],
    ego: EgoMap | None = None,
    k: int = DEFAULT_K,
) -> list[TrajectoryCandidate]:
    """网络打分 + 终点残差。硬碰撞过滤之后再做角向 NMS。"""

    pooled: list[TrajectoryCandidate] = []
    for anchor in anchors:
        residual = residuals[anchor.index]
        pts = apply_endpoint_residual(anchor.pts, residual)
        if _blocked(ego, pts):
            continue
        pooled.append(
            candidate_from_anchor(
                anchor,
                score=float(scores[anchor.index]),
                residual=residual,
                ego=ego,
            )
        )
    return angular_nms(pooled, k)


def world_to_body(
    position: Sequence[float],
    forward: Sequence[float],
    world: Sequence[float],
) -> tuple[float, float]:
    """body_to_world 的逆：返回 (forward_m, left_m)。"""

    hx, _hy, hz = float(forward[0]), float(forward[1]), float(forward[2])
    norm = math.hypot(hx, hz) or 1.0
    hx, hz = hx / norm, hz / norm
    left_x, left_z = hz, -hx
    dx = float(world[0]) - float(position[0])
    dz = float(world[2]) - float(position[2])
    return dx * hx + dz * hz, dx * left_x + dz * left_z


def body_roundtrip(
    position: tuple[float, float, float],
    forward: tuple[float, float, float],
    forward_m: float,
    left_m: float,
) -> tuple[float, float]:
    world = body_to_world(position, forward, forward_m, left_m)
    return world_to_body(position, forward, world)


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _reindex(index: int, candidate: TrajectoryCandidate) -> TrajectoryCandidate:
    if candidate.id == index:
        return candidate
    return replace(candidate, id=index)
