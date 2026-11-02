"""在 CWP 离散峰上闭环搜索：每选一个点只走 1m，再在新位置重新跑 CWP。

执行与 habitat_eval 相同：用峰的 polar d 规划，max_distance_m=1.0。
Habitat 动作预算与搜索跳数上限默认 860。
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from ..waypoint_exec import (
    FORWARD,
    LEFT,
    MAX_FORWARD_STEPS,
    cap_forward_actions,
    plan_waypoint_actions,
)

STOP_M = 1.5
NEAR_M = 5.0
ARRIVE_M = 0.3
MISS_M = 0.5
SNAP_M = 0.5
GEO_SLACK = 1.5
MAX_SEARCH_STEPS = 860
MAX_EXPANSIONS = MAX_SEARCH_STEPS
HOP_M = 1.0
REPLAY_ATTEMPTS = 8
KEEP_CANDIDATES = 3
VISIT_M = 0.5
HEADING_BINS = 12
EXEC_GAP_M = 0.3

Point = tuple[float, float, float]
Geodesic = Callable[[Point, Point], float]
CandidateFn = Callable[["Pose"], Sequence[Sequence[float]]]
Stepper = Callable[[Sequence[int]], "StepEffect"]


@dataclass(frozen=True)
class Pose:
    position: Point
    forward: Point


@dataclass(frozen=True)
class SearchResult:
    positions: tuple[Point, ...]
    reached: bool
    expansions: int
    remaining_m: float
    length_m: float
    steps: int
    ne_steps: float
    ne_band: int | None
    min_remaining_m: float
    entered_5m: bool
    path_indices: tuple[int, ...] = ()
    nodes: tuple[_Node, ...] = ()
    peak_ids: tuple[int | None, ...] = ()
    choices: tuple[dict[str, float | int] | None, ...] = ()
    commands: tuple[Point, ...] = ()


@dataclass(frozen=True)
class StepEffect:
    position: Point
    forward: Point
    collided: bool
    moved_m: float
    done: bool


@dataclass(frozen=True)
class HopReport:
    target: Point
    actual: Point
    collided: bool
    truncated: bool
    chunks: int
    shortfall_m: float
    missed: bool


@dataclass(frozen=True)
class ReplayResult:
    hops: tuple[HopReport, ...]
    trace: tuple[Point, ...]
    reached: bool
    remaining_m: float
    failed_hop: int | None
    end: Point
    step_limit: bool


@dataclass(frozen=True)
class PeakChoice:
    """一个候选峰。position 是吸附后的搜索点，command 是和 val_unseen 测试相同的机体投影。"""

    position: Point
    peak_id: int | None = None
    spec: dict[str, float | int] | None = None
    command: Point | None = None


@dataclass
class _Node:
    pose: Pose
    g: float
    remaining: float
    parent: int
    hops: int
    peak_id: int | None = None
    spec: dict[str, float | int] | None = None
    command: Point | None = None


def _as_choice(raw: Any) -> tuple[Point, int | None, dict[str, float | int] | None, Point]:
    if isinstance(raw, PeakChoice):
        point = _point(raw.position)
        return point, raw.peak_id, raw.spec, _point(raw.command) if raw.command is not None else point
    point = _point(raw)
    return point, None, None, point


def _public_spec(item: dict[str, float | int] | None) -> dict[str, float | int] | None:
    """只保留训练里用的峰身份，不带世界坐标。"""

    if not isinstance(item, dict) or "i" not in item or "d" not in item or "deg" not in item:
        return None
    return {"i": int(item["i"]), "d": float(item["d"]), "deg": float(item["deg"])}


def _exec_distance_m(
    spec: dict[str, float | int] | None,
    command: Point,
    origin: Point,
    step_m: float,
) -> float:
    """与 habitat_eval 相同：有 CWP polar d 就用 d，否则退回水平距离。"""

    if isinstance(spec, dict) and spec.get("d") is not None:
        return float(spec["d"]) or step_m
    return max(horizontal(origin, command), step_m)


def horizontal(left: Sequence[float], right: Sequence[float]) -> float:
    return math.hypot(float(left[0]) - float(right[0]), float(left[2]) - float(right[2]))


def search_discrete(
    start: Pose,
    goal: Sequence[float],
    candidates: CandidateFn,
    geodesic: Geodesic,
    *,
    stop_m: float = STOP_M,
    max_expansions: int = MAX_EXPANSIONS,
    keep: int = KEEP_CANDIDATES,
) -> SearchResult:
    """展开到预算用完。先按 NE 的 1/2/3/4 米档，再取跳数最少的轨迹。"""

    target = _point(goal)
    nodes = [_Node(start, 0.0, _remaining(geodesic, start.position, target), -1, 0)]
    heap: list[tuple[float, float, int]] = [(_score(nodes[0], stop_m), nodes[0].remaining, 0)]
    expanded: set[tuple[tuple[int, int], int]] = set()
    expansions = 0
    while heap and expansions < max_expansions:
        _fscore, _left, index = heapq.heappop(heap)
        node = nodes[index]
        key = _visit_key(node.pose)
        if key in expanded:
            continue
        expanded.add(key)
        expansions += 1
        options: list[tuple[float, float, float, Point, int | None, dict[str, float | int] | None, Point]] = []
        for raw in candidates(node.pose):
            point, peak_id, spec, command = _as_choice(raw)
            hop_euclid = horizontal(node.pose.position, point)
            if hop_euclid < 1e-3:
                continue
            hop_geo = float(geodesic(node.pose.position, point))
            if not math.isfinite(hop_geo) or hop_geo > GEO_SLACK * hop_euclid + 1e-6:
                continue
            child_remaining = _remaining(geodesic, point, target)
            if not math.isfinite(child_remaining):
                continue
            g = node.g + hop_geo
            score = g + max(0.0, child_remaining - stop_m)
            options.append((score, child_remaining, g, point, peak_id, spec, command))
        options.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        for _score_value, child_remaining, g, point, peak_id, spec, command in options[:keep]:
            child = _Node(
                Pose(point, _direction(node.pose.position, point)),
                g,
                child_remaining,
                index,
                node.hops + 1,
                peak_id,
                spec,
                command,
            )
            nodes.append(child)
            heapq.heappush(heap, (_score(child, stop_m), child.remaining, len(nodes) - 1))
    return _pack(nodes, _select_trajectory(nodes), expansions, stop_m)


def search_execute_loop(
    start: Pose,
    goal: Sequence[float],
    candidates: CandidateFn,
    step: Stepper,
    geodesic: Geodesic,
    *,
    stop_m: float = STOP_M,
    max_steps: int = MAX_SEARCH_STEPS,
    turn_deg: float = 15.0,
    step_m: float = 0.25,
    hop_m: float = HOP_M,
    keep: int = KEEP_CANDIDATES,
) -> tuple[SearchResult, ReplayResult]:
    """在当前位置跑 CWP，选一个峰，只执行 hop_m 米，再搜。"""

    target = _point(goal)
    pose = start
    search_points = [start.position]
    peak_ids: list[int | None] = [None]
    choices: list[dict[str, float | int] | None] = [None]
    commands = [start.position]
    hops: list[HopReport] = []
    trace = [start.position]
    expansions = 0
    step_limit = False
    failed: int | None = None
    min_remaining = _remaining(geodesic, pose.position, target)
    remain = min_remaining
    while expansions < max_steps:
        remain = _remaining(geodesic, pose.position, target)
        if math.isfinite(remain):
            min_remaining = min(min_remaining, remain)
        if math.isfinite(remain) and remain <= stop_m:
            break
        expansions += 1
        ranked = _rank_peaks(pose, candidates(pose), geodesic, target)[:keep]
        if not ranked:
            effect = step([LEFT, LEFT])
            pose = Pose(_point(effect.position), _point(effect.forward))
            trace.append(pose.position)
            if effect.done:
                step_limit = True
                break
            continue
        _score_value, _child_remaining, _g, point, peak_id, spec, command = ranked[0]
        search_points.append(point)
        peak_ids.append(peak_id)
        choices.append(spec)
        commands.append(command)
        distance = _exec_distance_m(spec, command, pose.position, step_m)
        actions = plan_waypoint_actions(
            pose.forward,
            pose.position,
            command,
            distance,
            turn_deg=turn_deg,
            step_m=step_m,
            max_distance_m=hop_m,
        )
        truncated = distance > hop_m + 1e-6
        if not any(action == FORWARD for action in actions):
            hops.append(
                HopReport(command, pose.position, False, truncated, 0, distance, distance > MISS_M)
            )
            break
        effect = step(actions)
        pose = Pose(_point(effect.position), _point(effect.forward))
        trace.append(pose.position)
        shortfall = horizontal(pose.position, command)
        hops.append(
            HopReport(
                command,
                pose.position,
                bool(effect.collided),
                truncated,
                1,
                shortfall,
                (not effect.collided) and shortfall > MISS_M,
            )
        )
        if effect.collided:
            failed = len(hops) - 1
            break
        if effect.done:
            step_limit = True
            break
        if effect.moved_m < 1e-3:
            break
    remain = _remaining(geodesic, pose.position, target)
    if math.isfinite(remain):
        min_remaining = min(min_remaining, remain)
    hops_n = len(hops)
    length = 0.0
    for index in range(1, len(trace)):
        length += horizontal(trace[index - 1], trace[index])
    found = SearchResult(
        positions=tuple(search_points),
        reached=math.isfinite(remain) and remain <= stop_m,
        expansions=expansions,
        remaining_m=remain,
        length_m=length,
        steps=hops_n,
        ne_steps=remain * hops_n if hops_n > 0 and math.isfinite(remain) else math.inf,
        ne_band=_ne_band(remain),
        min_remaining_m=min_remaining,
        entered_5m=math.isfinite(min_remaining) and min_remaining <= NEAR_M,
        peak_ids=tuple(peak_ids),
        choices=tuple(choices),
        commands=tuple(commands),
    )
    replay = ReplayResult(
        hops=tuple(hops),
        trace=tuple(trace),
        reached=found.reached,
        remaining_m=remain,
        failed_hop=failed,
        end=pose.position,
        step_limit=step_limit,
    )
    return found, replay


def _rank_peaks(
    pose: Pose,
    peaks: Sequence[Any],
    geodesic: Geodesic,
    goal: Point,
) -> list[tuple[float, float, float, Point, int | None, dict[str, float | int] | None, Point]]:
    options: list[tuple[float, float, float, Point, int | None, dict[str, float | int] | None, Point]] = []
    for raw in peaks:
        point, peak_id, spec, command = _as_choice(raw)
        hop_euclid = horizontal(pose.position, command)
        if hop_euclid < 1e-3:
            continue
        hop_geo = float(geodesic(pose.position, point))
        if not math.isfinite(hop_geo) or hop_geo > GEO_SLACK * hop_euclid + 1e-6:
            continue
        child_remaining = _remaining(geodesic, point, goal)
        if not math.isfinite(child_remaining):
            continue
        score = hop_geo + max(0.0, child_remaining - STOP_M)
        options.append((score, child_remaining, hop_geo, point, peak_id, spec, command))
    options.sort(key=lambda item: (item[1], item[0], item[2], item[3]))
    return options


def replay_path(
    start: Pose,
    peaks: Sequence[Sequence[float]],
    goal: Sequence[float],
    step: Stepper,
    geodesic: Geodesic,
    *,
    turn_deg: float = 15.0,
    step_m: float = 0.25,
    stop_m: float = STOP_M,
    arrive_m: float = ARRIVE_M,
    miss_m: float = MISS_M,
) -> ReplayResult:
    """朝每个峰走完，碰撞后不再执行后面的峰。"""

    pose = start
    trace = [start.position]
    hops: list[HopReport] = []
    failed: int | None = None
    step_limit = False
    for hop_index, raw in enumerate(peaks):
        target = _point(raw)
        distance = horizontal(pose.position, target)
        budget = _forward_count(
            pose,
            target,
            distance,
            turn_deg=turn_deg,
            step_m=step_m,
            arrive_m=arrive_m,
        )
        used = 0
        chunks = 0
        truncated = budget > MAX_FORWARD_STEPS
        collided = False
        while horizontal(pose.position, target) > arrive_m and used < budget:
            remaining_steps = budget - used
            actions = plan_waypoint_actions(
                pose.forward,
                pose.position,
                target,
                max(horizontal(pose.position, target), step_m),
                turn_deg=turn_deg,
                step_m=step_m,
            )
            capped = _limit_forwards(cap_forward_actions(actions), remaining_steps)
            if not any(action == FORWARD for action in capped):
                break
            chunks += 1
            effect = step(capped)
            used += sum(action == FORWARD for action in capped)
            pose = Pose(_point(effect.position), _point(effect.forward))
            trace.append(pose.position)
            if effect.collided:
                collided = True
                break
            if effect.done:
                step_limit = True
                break
            if effect.moved_m < 1e-3:
                break
        shortfall = horizontal(pose.position, target)
        hops.append(
            HopReport(
                target=target,
                actual=pose.position,
                collided=collided,
                truncated=truncated,
                chunks=chunks,
                shortfall_m=shortfall,
                missed=(not collided) and shortfall > miss_m,
            )
        )
        if collided or step_limit:
            if collided:
                failed = hop_index
            break
    end = pose.position
    remaining = _remaining(geodesic, end, _point(goal))
    return ReplayResult(
        hops=tuple(hops),
        trace=tuple(trace),
        reached=remaining <= stop_m,
        remaining_m=remaining,
        failed_hop=failed,
        end=end,
        step_limit=step_limit,
    )


def build_record(search: SearchResult, replay: ReplayResult) -> dict[str, Any]:
    search_end = search.positions[-1]
    return {
        "search_reached": search.reached,
        "exec_reached": replay.reached,
        "search_end": _xyz(search_end),
        "exec_end": _xyz(replay.end),
        "end_gap_m": _finite(horizontal(search_end, replay.end)),
        "search_remaining_m": _finite(search.remaining_m),
        "exec_remaining_m": _finite(replay.remaining_m),
        "search_length_m": _finite(search.length_m),
        "steps": search.steps,
        "ne_steps": _finite(search.ne_steps),
        "ne_band": search.ne_band,
        "min_remaining_m": _finite(search.min_remaining_m),
        "entered_5m": search.entered_5m,
        "expansions": search.expansions,
        "failed_hop": replay.failed_hop,
        "collided": any(hop.collided for hop in replay.hops),
        "step_limit": replay.step_limit,
        "search_points": [_xyz(point) for point in search.positions],
        "peak_ids": [None if item is None else int(item) for item in search.peak_ids],
        "choices": [_public_spec(item) for item in search.choices],
        "command_points": [_xyz(point) for point in search.commands],
        "exec_trace": [_xyz(point) for point in replay.trace],
        "hops": [
            {
                "target": _xyz(hop.target),
                "actual": _xyz(hop.actual),
                "collided": hop.collided,
                "truncated": hop.truncated,
                "chunks": hop.chunks,
                "shortfall_m": _finite(hop.shortfall_m),
                "missed": hop.missed,
            }
            for hop in replay.hops
        ],
    }


def scene_name(episode: Any) -> str:
    return str(episode.scene_id).split("/")[-2]


def episode_key(episode: Any) -> str:
    return f"{scene_name(episode)}_{int(episode.episode_id)}"


def task_key(
    scene: str,
    start: Sequence[float],
    goal: Sequence[float],
    forward: Sequence[float],
) -> tuple[str, tuple[float, float, float], tuple[float, float, float], int]:
    """同一场景、同一起点位姿、同一终点时，只复用离散点轨迹。"""

    return (scene, tuple(_xyz(start)), tuple(_xyz(goal)), _heading_bin(_point(forward)))


def load_only_keys(path: Path) -> list[tuple[str, int]]:
    """从失败归档里取出要重搜的 episode，同一条只留一次。"""

    keys: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (str(row["scene_id"]), int(row["episode_id"]))
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
    return keys


def assign_episodes(
    episodes: Sequence[Any],
    *,
    rank: int,
    world_size: int,
    limit: int | None,
    finished: set[str],
) -> list[Any]:
    """按场景整块分给各个 rank，避免每张卡都加载全部场景。"""

    scenes = sorted({scene_name(episode) for episode in episodes})
    mine = set(scenes[rank::world_size])
    chosen = [
        episode
        for episode in episodes
        if scene_name(episode) in mine and episode_key(episode) not in finished
    ]
    if limit is not None:
        return chosen[:limit]
    return chosen


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    search_count = sum(bool(row["search_reached"]) for row in rows)
    exec_count = sum(bool(row["exec_reached"]) for row in rows)
    search_only = sum(bool(row["search_reached"]) and not bool(row["exec_reached"]) for row in rows)
    outside_5m = sum(row.get("entered_5m") is False for row in rows)
    collisions = sum(row.get("collided") is True for row in rows)
    return {
        "episodes": count,
        "search_reached": round(search_count / count, 4) if count else 0.0,
        "exec_reached": round(exec_count / count, 4) if count else 0.0,
        "search_reached_count": search_count,
        "exec_reached_count": exec_count,
        "search_only": search_only,
        "outside_5m": outside_5m,
        "collisions": collisions,
    }


def exec_within(row: dict[str, Any], max_remaining_m: float = 3.0) -> bool:
    """search 和 exec 都到达，且执行后剩余距离不超过上限。"""

    if not (row.get("search_reached") and row.get("exec_reached")):
        return False
    remaining = row.get("exec_remaining_m")
    if remaining is None:
        return False
    return float(remaining) <= max_remaining_m


def select_exec(rows: Sequence[dict[str, Any]], max_remaining_m: float = 3.0) -> list[dict[str, Any]]:
    return [row for row in rows if exec_within(row, max_remaining_m)]


def write_all(output: Path, split: str) -> dict[str, int | str]:
    rows = _load_rows(output / split)
    dest = output / split / "all.jsonl"
    _write_full(dest, rows)
    return {"episodes": len(rows), "written": len(rows), "path": str(dest)}


def write_exec(output: Path, split: str, max_remaining_m: float = 3.0) -> dict[str, int | float]:
    rows = _load_rows(output / split)
    chosen = select_exec(rows, max_remaining_m)
    dest = output / split / f"exec{max_remaining_m:g}m.jsonl"
    _write_full(dest, chosen)
    return {
        "episodes": len(rows),
        "written": len(chosen),
        "max_remaining_m": max_remaining_m,
        "path": str(dest),
    }


def split_outcomes(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """双成功一份，搜索或执行任一失败的进另一份。"""

    success = [row for row in rows if row.get("search_reached") and row.get("exec_reached")]
    failure = [row for row in rows if not (row.get("search_reached") and row.get("exec_reached"))]
    return success, failure


def write_outcomes(output: Path, split: str) -> dict[str, int]:
    rows = _load_rows(output / split)
    success, failure = split_outcomes(rows)
    dest = output / split
    _write_full(dest / "success.jsonl", success)
    _write_full(dest / "failure.jsonl", failure)
    return {"episodes": len(rows), "success": len(success), "failure": len(failure)}


def _write_full(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def merge_split(output: Path, split: str) -> dict[str, Any]:
    rows = _load_rows(output / split)
    stats = summarize(rows)
    dest = output / split
    dest.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (dest / "paths.jsonl").write_text(body, encoding="utf-8")
    _write_rows(dest / "outside_5m.jsonl", [row for row in rows if row.get("entered_5m") is False])
    _write_rows(dest / "collisions.jsonl", [row for row in rows if row.get("collided") is True])
    (dest / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def run_search(
    *,
    output: Path,
    split: str,
    rank: int,
    world_size: int,
    limit: int | None,
    max_steps: int = MAX_SEARCH_STEPS,
    only: Path | None = None,
    dataset: str = "r2r",
    rxr_lang: str = "en",
) -> int:
    os.environ["CWP_BATCH_RENDER"] = "1"
    from ..habitat_eval import open_env
    from ..rgbd_cwp import RGBDWaypointGenerator, forward_from_rotation
    from .collect import load_gt
    from .topdown import FloorMaps, label_font, render_discrete_path

    split_dir = output / split
    shard = split_dir / f"shard-{rank}"
    shard.mkdir(parents=True, exist_ok=True)
    topdown_dir = split_dir / "topdown"
    topdown_dir.mkdir(parents=True, exist_ok=True)
    done_path = shard / "done.txt"
    jsonl_path = shard / "paths.jsonl"
    finished: set[str] = set()
    for done in split_dir.glob("shard-*/done.txt"):
        finished.update(_finished(done))
    only_keys = load_only_keys(only) if only is not None else None
    env, turn_deg, step_m, env_max_steps = open_env(
        shard,
        100000,
        split,
        rank=0,
        world_size=1,
        episode_keys=only_keys,
        dataset=dataset,
        rxr_lang=rxr_lang,
        max_episode_steps=max_steps,
    )
    hop_budget = int(env_max_steps)
    written = 0
    try:
        chosen = assign_episodes(
            list(env.episodes),
            rank=rank,
            world_size=world_size,
            limit=limit,
            finished=finished,
        )
        env.episodes = chosen
        env.total_episodes = len(chosen)
        env._current_episode_index = 0
        scenes = sorted({scene_name(episode) for episode in chosen})
        print(
            f"rank {rank} scenes={len(scenes)} pending={len(chosen)} finished={len(finished)} "
            f"max_steps={hop_budget} turn={turn_deg} dataset={dataset}",
            flush=True,
        )
        if not chosen:
            return 0
        generator = RGBDWaypointGenerator("cuda:0")
        gt = load_gt(split, dataset=dataset)
        font = label_font()
        floors: dict[str, FloorMaps] = {}
        while env.is_running:
            observation = env.reset()
            if not env.is_running or observation is None:
                break
            episode = env.get_current_episode()
            scene = scene_name(episode)
            episode_id = int(episode.episode_id)
            identity = f"{scene}_{episode_id}"
            goal = _point(episode.goals[0].position)
            sim = env._env.sim
            state = sim.get_agent_state()
            start_position = _point(state.position)
            start_forward = _point(forward_from_rotation(state.rotation))
            start_rotation = _copy_rotation(state.rotation)
            start = Pose(start_position, start_forward)
            reused_from: int | None = None

            def geodesic(left: Point, right: Point, sim=sim) -> float:
                return measure_geodesic(sim.pathfinder, left, right)

            def candidates(pose: Pose, sim=sim, generator=generator) -> list[Point]:
                return _peaks(sim, generator, pose)

            found, replay = search_execute_loop(
                start,
                goal,
                candidates,
                _simulator_step(env, sim, hop_budget, forward_from_rotation),
                geodesic,
                max_steps=hop_budget,
                turn_deg=turn_deg,
                step_m=step_m,
            )
            _place(sim, start_position, start_rotation)
            cleared = not any(hop.collided for hop in replay.hops)
            record = build_record(found, replay)
            record["scene_id"] = scene
            record["episode_id"] = episode_id
            record["reused_from"] = reused_from
            record["discarded_paths"] = 0
            record["collided"] = not cleared
            record["topdown"] = f"topdown/{identity}.jpg"
            row = gt.get(str(episode_id)) or gt.get(episode_id)
            reference = [] if not isinstance(row, dict) else row.get("locations") or []
            maps = floors.get(scene)
            if maps is None:
                maps = FloorMaps(sim)
                floors[scene] = maps
            _walkable, color = maps.get(start_position[1])
            image = render_discrete_path(
                color=color,
                sim=sim,
                reference=reference,
                search_points=found.positions,
                exec_trace=replay.trace,
                goal=goal,
                search_reached=found.reached,
                exec_reached=replay.reached,
                failed_hop=replay.failed_hop,
                truncated_hops=[index for index, hop in enumerate(replay.hops) if hop.truncated],
                missed_hops=[index for index, hop in enumerate(replay.hops) if hop.missed],
                search_remaining_m=found.remaining_m,
                exec_remaining_m=replay.remaining_m,
                ne_steps=found.ne_steps,
                ne_band=found.ne_band,
                steps=found.steps,
                min_remaining_m=found.min_remaining_m,
                mark_exec=horizontal(found.positions[-1], replay.end) > EXEC_GAP_M,
                font=font,
            )
            image.save(topdown_dir / f"{identity}.jpg", quality=90)
            with jsonl_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            with done_path.open("a", encoding="utf-8") as stream:
                stream.write(identity + "\n")
            written += 1
            print(
                f"{identity} expansions={found.expansions} search={found.reached} "
                f"exec={replay.reached} steps={found.steps} ne={found.remaining_m:.2f} "
                f"min_ne={found.min_remaining_m:.2f} collided={record['collided']} "
                f"reused_from={reused_from}",
                flush=True,
            )
    finally:
        env.close()
    return written


def _peaks(sim: Any, generator: Any, pose: Pose) -> list[Point]:
    from ..candidates import body_to_world, coerce_points
    from ..rgbd_cwp import forward_from_rotation, rotation_from_forward

    _place(sim, pose.position, rotation_from_forward(pose.forward))
    state = sim.get_agent_state()
    actual = _point(state.position)
    if math.dist(actual, pose.position) > SNAP_M:
        return []
    forward = _point(forward_from_rotation(state.rotation))
    raw_points, _front, _timings = generator.predict(sim)
    found: list[PeakChoice] = []
    for point in coerce_points(list(raw_points)):
        spec = _public_spec(point.compact())
        world = body_to_world(actual, forward, point.forward_m, point.left_m)
        snapped = _snap(sim, world)
        if snapped is not None:
            found.append(PeakChoice(snapped, None if spec is None else int(spec["i"]), spec, _point(world)))
    return found


def _simulator_step(env: Any, sim: Any, max_steps: int, forward_from_rotation: Any) -> Stepper:
    from ..habitat_eval import _apply_actions

    steps = 0

    def step(actions: Sequence[int]) -> StepEffect:
        nonlocal steps
        done, steps, moved, collided, _forwarded = _apply_actions(env, list(actions), steps, max_steps)
        state = sim.get_agent_state()
        return StepEffect(
            _point(state.position),
            _point(forward_from_rotation(state.rotation)),
            bool(collided),
            float(moved),
            bool(done),
        )

    return step


def path_length(pathfinder: Any, path: Any) -> float:
    """find_path 成功时返回路径长度。没有路时返回 inf。接口错误直接抛出。"""

    if not pathfinder.find_path(path):
        return math.inf
    distance = float(path.geodesic_distance)
    if not math.isfinite(distance):
        return math.inf
    return distance


def measure_geodesic(pathfinder: Any, start: Sequence[float], end: Sequence[float]) -> float:
    import habitat_sim
    import numpy as np

    path = habitat_sim.ShortestPath()
    path.requested_start = np.asarray(start, dtype=np.float32)
    path.requested_end = np.asarray(end, dtype=np.float32)
    return path_length(pathfinder, path)


def _snap(sim: Any, world: Point) -> Point | None:
    import numpy as np

    pathfinder = sim.pathfinder
    snapped = pathfinder.snap_point(np.asarray(world, dtype=np.float32))
    if not pathfinder.is_navigable(snapped):
        return None
    point = _point(snapped)
    if not all(math.isfinite(value) for value in point):
        return None
    if math.dist(point, world) > SNAP_M:
        return None
    return point


def _place(sim: Any, position: Sequence[float], rotation: Any) -> None:
    import numpy as np

    sim.set_agent_state(np.asarray(position, dtype=np.float32), rotation)


def _copy_rotation(rotation: Any) -> Any:
    import quaternion

    return quaternion.quaternion(
        float(rotation.w),
        float(rotation.x),
        float(rotation.y),
        float(rotation.z),
    )


def _forward_count(
    pose: Pose,
    target: Point,
    distance: float,
    *,
    turn_deg: float,
    step_m: float,
    arrive_m: float,
) -> int:
    if distance <= arrive_m:
        return 0
    actions = plan_waypoint_actions(
        pose.forward,
        pose.position,
        target,
        distance,
        turn_deg=turn_deg,
        step_m=step_m,
    )
    return sum(action == FORWARD for action in actions)


def _limit_forwards(actions: Sequence[int], remaining: int) -> list[int]:
    kept: list[int] = []
    forwards = 0
    for action in actions:
        if int(action) == FORWARD:
            if forwards >= remaining:
                break
            forwards += 1
        kept.append(int(action))
    return kept


def _remaining(geodesic: Geodesic, origin: Point, goal: Point) -> float:
    return float(geodesic(origin, goal))


def _pack(
    nodes: list[_Node],
    index: int,
    expansions: int,
    stop_m: float,
    blocked: set[tuple[int, int]] | None = None,
) -> SearchResult:
    chosen_index = index
    chain: list[_Node] = []
    indices: list[int] = []
    while index >= 0:
        chain.append(nodes[index])
        indices.append(index)
        index = nodes[index].parent
    chain.reverse()
    indices.reverse()
    chosen = chain[-1]
    finite = [
        node.remaining
        for idx, node in enumerate(nodes)
        if math.isfinite(node.remaining) and not (blocked and _path_blocked(nodes, idx, blocked))
    ]
    min_remaining = min(finite) if finite else math.inf
    ne_steps = chosen.remaining * chosen.hops if chosen.hops > 0 and math.isfinite(chosen.remaining) else math.inf
    return SearchResult(
        positions=tuple(node.pose.position for node in chain),
        reached=chosen.remaining <= stop_m,
        expansions=expansions,
        remaining_m=chosen.remaining,
        length_m=chosen.g,
        steps=chosen.hops,
        ne_steps=ne_steps,
        ne_band=_ne_band(chosen.remaining),
        min_remaining_m=min_remaining,
        entered_5m=min_remaining <= NEAR_M,
        path_indices=tuple(indices),
        nodes=tuple(nodes),
        peak_ids=tuple(node.peak_id for node in chain),
        choices=tuple(node.spec for node in chain),
        commands=tuple(node.pose.position if node.command is None else node.command for node in chain),
    )


def _select_trajectory(nodes: list[_Node], blocked: set[tuple[int, int]] | None = None) -> int:
    best = 0
    best_key = _trajectory_key(nodes[0])
    for index, node in enumerate(nodes):
        if blocked and _path_blocked(nodes, index, blocked):
            continue
        key = _trajectory_key(node)
        if index == 0 or key < best_key:
            best = index
            best_key = key
    return best


def choose_path(found: SearchResult, blocked: set[tuple[int, int]]) -> SearchResult:
    """丢掉含碰撞边的轨迹后，按 NE 档和跳数再选一条。"""

    nodes = list(found.nodes)
    if not nodes:
        return found
    return _pack(nodes, _select_trajectory(nodes, blocked), found.expansions, STOP_M, blocked)


def drop_colliding_edge(found: SearchResult, failed_hop: int | None, blocked: set[tuple[int, int]]) -> SearchResult | None:
    if failed_hop is None or failed_hop + 1 >= len(found.path_indices):
        return None
    blocked.add((found.path_indices[failed_hop], found.path_indices[failed_hop + 1]))
    nxt = choose_path(found, blocked)
    if nxt.path_indices == found.path_indices:
        return None
    return nxt


def _hop_targets(found: SearchResult) -> tuple[Point, ...]:
    """回放走向和测试相同的机体投影，不用吸附后的搜索点。"""

    if found.commands:
        return found.commands[1:]
    return found.positions[1:]


def _replay_without_collision(
    *,
    start: Pose,
    found: SearchResult,
    goal: Point,
    sim: Any,
    env: Any,
    max_steps: int,
    forward_from_rotation: Any,
    geodesic: Geodesic,
    turn_deg: float,
    step_m: float,
    start_position: Point,
    start_rotation: Any,
) -> tuple[SearchResult, ReplayResult, int]:
    """回放碰撞的边从候选里删掉，直到留下一条不碰撞的轨迹。"""

    blocked: set[tuple[int, int]] = set()
    discarded = 0
    current = found
    for _attempt in range(REPLAY_ATTEMPTS):
        _place(sim, start_position, start_rotation)
        replay = replay_path(
            start,
            _hop_targets(current),
            goal,
            _simulator_step(env, sim, max_steps, forward_from_rotation),
            geodesic,
            turn_deg=turn_deg,
            step_m=step_m,
        )
        if not any(hop.collided for hop in replay.hops):
            return current, replay, discarded
        discarded += 1
        if not current.nodes:
            break
        nxt = drop_colliding_edge(current, replay.failed_hop, blocked)
        if nxt is None or nxt.steps == 0:
            break
        current = nxt
    nodes = list(current.nodes) if current.nodes else []
    start_only = _pack(nodes, 0, current.expansions, STOP_M) if nodes else current
    return start_only, _empty_replay(start, goal, geodesic), discarded


def _empty_replay(start: Pose, goal: Sequence[float], geodesic: Geodesic) -> ReplayResult:
    remaining = _remaining(geodesic, start.position, _point(goal))
    return ReplayResult((), (start.position,), remaining <= STOP_M, remaining, None, start.position, False)


def _path_blocked(nodes: list[_Node], index: int, blocked: set[tuple[int, int]]) -> bool:
    while nodes[index].parent >= 0:
        if (nodes[index].parent, index) in blocked:
            return True
        index = nodes[index].parent
    return False


def _ne_band(remaining: float) -> int | None:
    if not math.isfinite(remaining):
        return None
    if remaining <= 1.0:
        return 1
    if remaining <= 2.0:
        return 2
    if remaining <= 3.0:
        return 3
    if remaining <= 4.0:
        return 4
    return None


def _trajectory_key(node: _Node) -> tuple[float, float, float, float, float]:
    """先保留 remaining<=1.5 的到达路径，再比 NE 档和跳数。"""

    ne = node.remaining if math.isfinite(node.remaining) else math.inf
    reached = 0.0 if ne <= STOP_M else 1.0
    band = _ne_band(ne)
    if band is None:
        return (reached, 5.0, ne, float(node.hops), node.g)
    return (reached, float(band), float(node.hops), ne, node.g)


def _write_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    kept = [_listing(row) for row in rows]
    body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept)
    path.write_text(body, encoding="utf-8")


def _listing(row: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "scene_id",
        "episode_id",
        "search_reached",
        "exec_reached",
        "entered_5m",
        "collided",
        "min_remaining_m",
        "search_remaining_m",
        "exec_remaining_m",
        "steps",
        "ne_steps",
        "ne_band",
        "reused_from",
        "discarded_paths",
        "failed_hop",
        "expansions",
    )
    return {key: row.get(key) for key in keys if key in row}


def _score(node: _Node, stop_m: float) -> float:
    return node.g + max(0.0, node.remaining - stop_m)


def _visit_key(pose: Pose) -> tuple[tuple[int, int], int]:
    return (
        (_bucket(pose.position[0], VISIT_M), _bucket(pose.position[2], VISIT_M)),
        _heading_bin(pose.forward),
    )


def _bucket(value: float, size: float) -> int:
    return int(math.floor(float(value) / size + 0.5))


def _heading_bin(forward: Point) -> int:
    angle = math.atan2(float(forward[0]), float(forward[2]))
    return int(round(angle / (2.0 * math.pi) * HEADING_BINS)) % HEADING_BINS


def _direction(origin: Point, target: Point) -> Point:
    dx = target[0] - origin[0]
    dz = target[2] - origin[2]
    norm = math.hypot(dx, dz)
    if norm < 1e-8:
        return (0.0, 0.0, 1.0)
    return (dx / norm, 0.0, dz / norm)


def _point(value: Sequence[float]) -> Point:
    return (float(value[0]), float(value[1]), float(value[2]))


def _xyz(point: Sequence[float]) -> list[float]:
    return [round(float(point[0]), 3), round(float(point[1]), 3), round(float(point[2]), 3)]


def _finite(value: float) -> float | None:
    if not math.isfinite(float(value)):
        return None
    return round(float(value), 3)


def _finished(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _load_rows(split_dir: Path) -> list[dict[str, Any]]:
    found: dict[tuple[str, int], dict[str, Any]] = {}
    order: list[tuple[str, int]] = []
    if not split_dir.is_dir():
        return []
    for path in sorted(split_dir.glob("shard-*/paths.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (str(row["scene_id"]), int(row["episode_id"]))
            if key not in found:
                order.append(key)
            found[key] = row
    return [found[key] for key in order]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="闭环搜索 val_unseen 上的 CWP 离散路径：与推理相同，选点后只走 1m，默认 860 步")
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--dataset", choices=("r2r", "rxr"), default="r2r")
    parser.add_argument("--output", required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=MAX_SEARCH_STEPS)
    parser.add_argument("--max-expansions", type=int, default=None, help="兼容旧参数，等同 --max-steps")
    parser.add_argument("--rxr-lang", default="en", help="RxR 语言: en/hi/te/all")
    parser.add_argument("--only", type=Path, default=None, help="只搜索这份 JSONL 里的 episode")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--outcomes", action="store_true")
    parser.add_argument("--select-remaining", type=float, default=None, help="写出 search/exec 都成功且 exec_remaining 不超过该米数的全量行")
    parser.add_argument("--select-all", action="store_true", help="写出该划分的全部轨迹")
    args = parser.parse_args(argv)
    output = Path(args.output)
    if args.select_all:
        counts = write_all(output, args.split)
        print(json.dumps(counts, ensure_ascii=False), flush=True)
        return
    if args.select_remaining is not None:
        counts = write_exec(output, args.split, args.select_remaining)
        print(json.dumps(counts, ensure_ascii=False), flush=True)
        return
    if args.outcomes:
        counts = write_outcomes(output, args.split)
        print(json.dumps(counts, ensure_ascii=False), flush=True)
        return
    if args.merge:
        stats = merge_split(output, args.split)
        print(json.dumps(stats, ensure_ascii=False), flush=True)
        return
    count = run_search(
        output=output,
        split=args.split,
        rank=args.rank,
        world_size=args.world_size,
        limit=args.limit,
        max_steps=args.max_expansions if args.max_expansions is not None else args.max_steps,
        only=args.only,
        dataset=args.dataset,
        rxr_lang=args.rxr_lang,
    )
    print(f"rank {args.rank} wrote {count}", flush=True)


if __name__ == "__main__":
    main()
