"""用 VLN-CE 的稠密 gt 轨迹给当前候选打硬标签。

测地距离由调用方传入，单测可以用欧氏距离代替。子句按路径弧长均分，
这只是近似：R2R 没有子指令对齐。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

from ..memory import split_clauses

STOP_M = 1.0
LOOKAHEAD_M = 1.0

Point = Sequence[float]
Geodesic = Callable[[Point, Point], float]


@dataclass(frozen=True)
class ExpertLabel:
    stop: bool
    index: int | None
    clause: str
    clause_index: int
    on_last_clause: bool
    goal_distance_m: float
    candidate_distance_m: float | None


def xz(point: Point) -> tuple[float, float]:
    return float(point[0]), float(point[2])


def euclidean(left: Point, right: Point) -> float:
    return math.dist(xz(left), xz(right))


def cumulative_arc(locations: Sequence[Point]) -> list[float]:
    totals = [0.0]
    for prev, nxt in zip(locations, locations[1:]):
        totals.append(totals[-1] + euclidean(prev, nxt))
    return totals


def closest_on_path(locations: Sequence[Point], origin: Point) -> tuple[float, float]:
    """原点到折线的最近点。返回 (弧长, 距离)。"""

    if not locations:
        return 0.0, math.inf
    best_arc = 0.0
    best = euclidean(origin, locations[0])
    totals = cumulative_arc(locations)
    ox, oz = xz(origin)
    for index, (start, end) in enumerate(zip(locations, locations[1:])):
        sx, sz = xz(start)
        ex, ez = xz(end)
        vx, vz = ex - sx, ez - sz
        length = math.hypot(vx, vz)
        if length < 1e-8:
            continue
        step = ((ox - sx) * vx + (oz - sz) * vz) / (length * length)
        step = min(1.0, max(0.0, step))
        px, pz = sx + step * vx, sz + step * vz
        dist = math.hypot(ox - px, oz - pz)
        if dist < best:
            best = dist
            best_arc = totals[index] + step * length
    end = euclidean(origin, locations[-1])
    if end < best:
        return totals[-1], end
    return best_arc, best


def closest_arc(locations: Sequence[Point], origin: Point) -> float:
    """原点到折线的最近点所对应的弧长。"""

    arc, _distance = closest_on_path(locations, origin)
    return arc


def path_distance(locations: Sequence[Point], origin: Point) -> float:
    """原点到 gt 折线的最短水平距离。"""

    _arc, distance = closest_on_path(locations, origin)
    return distance


def point_at_arc(locations: Sequence[Point], arc: float) -> tuple[float, float, float]:
    totals = cumulative_arc(locations)
    if arc <= 0 or len(locations) == 1:
        first = locations[0]
        return float(first[0]), float(first[1]), float(first[2])
    if arc >= totals[-1]:
        last = locations[-1]
        return float(last[0]), float(last[1]), float(last[2])
    for index in range(len(totals) - 1):
        if totals[index + 1] < arc:
            continue
        span = totals[index + 1] - totals[index]
        mix = 0.0 if span < 1e-8 else (arc - totals[index]) / span
        start, end = locations[index], locations[index + 1]
        return tuple(
            float(start[axis]) + mix * (float(end[axis]) - float(start[axis]))
            for axis in range(3)
        )
    last = locations[-1]
    return float(last[0]), float(last[1]), float(last[2])


def _recover_label(
    *,
    agent: Point,
    goal: Point,
    worlds: Sequence[tuple[int, Point]],
    geodesic: Geodesic,
    index: int,
    on_last: bool,
    goal_distance: float,
    include_clause: bool,
) -> ExpertLabel:
    """离开折线：候选代价 = 到目标的测地距离 + 从智能体到候选的距离。子句保持 continue。"""

    best_index: int | None = None
    best_cost = math.inf
    for candidate_index, world in worlds:
        goal_leg = float(geodesic(world, goal))
        if not math.isfinite(goal_leg):
            goal_leg = euclidean(world, goal)
        cost = goal_leg + euclidean(agent, world)
        if cost < best_cost:
            best_cost = cost
            best_index = int(candidate_index)
    clause = "continue" if include_clause else "done"
    return ExpertLabel(
        False,
        best_index,
        clause,
        index,
        on_last,
        goal_distance,
        None if best_index is None or not math.isfinite(best_cost) else best_cost,
    )


def clause_index_at_arc(arc: float, total: float, n_clauses: int) -> int:
    count = max(1, int(n_clauses))
    if total <= 1e-8:
        return count - 1
    index = int(arc / total * count)
    return min(count - 1, max(0, index))


def on_last_clause_near_goal(
    locations: Sequence[Point],
    goal: Point,
    n_clauses: int,
    *,
    stop_m: float = STOP_M,
) -> bool:
    """沿 gt 折线走到离目标不超过 stop_m 时，弧长子句是否已经是最后一句。"""

    if not locations:
        return True
    totals = cumulative_arc(locations)
    arc = 0.0
    for point, travelled in zip(locations, totals):
        arc = travelled
        if euclidean(point, goal) <= stop_m:
            break
    else:
        arc = totals[-1]
    return clause_index_at_arc(arc, totals[-1], n_clauses) >= max(1, n_clauses) - 1


def label_pose(
    *,
    locations: Sequence[Point],
    agent: Point,
    goal: Point,
    worlds: Sequence[tuple[int, Point]],
    instruction: str,
    geodesic: Geodesic,
    include_clause: bool,
    stop_m: float = STOP_M,
    lookahead_m: float = LOOKAHEAD_M,
    off_path_m: float | None = None,
) -> ExpertLabel:
    """goal 距离用 geodesic。在折线上选离前瞻点最近的候选；离开折线时改选能回到目标的候选。"""

    clauses = split_clauses(instruction)
    totals = cumulative_arc(locations)
    arc = closest_arc(locations, agent)
    index = clause_index_at_arc(arc, totals[-1] if totals else 0.0, len(clauses))
    on_last = index >= len(clauses) - 1
    goal_distance = float(geodesic(agent, goal))
    if not math.isfinite(goal_distance):
        goal_distance = euclidean(agent, goal)
    if goal_distance <= stop_m:
        clause = "done" if on_last or not include_clause else "continue"
        return ExpertLabel(True, None, clause if include_clause else "done", index, on_last, goal_distance, None)
    if off_path_m is not None and path_distance(locations, agent) > off_path_m:
        return _recover_label(
            agent=agent,
            goal=goal,
            worlds=worlds,
            geodesic=geodesic,
            index=index,
            on_last=on_last,
            goal_distance=goal_distance,
            include_clause=include_clause,
        )
    ahead = point_at_arc(locations, min(totals[-1] if totals else 0.0, arc + lookahead_m))
    best_index: int | None = None
    best_distance = math.inf
    for candidate_index, world in worlds:
        distance = float(geodesic(world, ahead))
        if distance < best_distance:
            best_distance = distance
            best_index = int(candidate_index)
    if best_index is None or not math.isfinite(best_distance):
        best_index = None
        best_distance = math.inf
        for candidate_index, world in worlds:
            distance = euclidean(world, ahead)
            if distance < best_distance:
                best_distance = distance
                best_index = int(candidate_index)
    finished_segment = (not on_last) and clause_index_at_arc(
        min(totals[-1] if totals else 0.0, arc + lookahead_m),
        totals[-1] if totals else 0.0,
        len(clauses),
    ) > index
    clause = "done" if include_clause and finished_segment else "continue"
    return ExpertLabel(
        False,
        best_index,
        clause,
        index,
        on_last,
        goal_distance,
        None if best_index is None else best_distance,
    )
