"""把双成功的搜索轨迹重放成只监督选点的 Jev 训练行。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from ..candidates import body_to_world, coerce_points
from .discrete_search import SNAP_M, STOP_M, _direction, exec_within, horizontal

_WAYPOINT = (
    "Follow the instruction. Pick the waypoint that continues it. "
    "Choose stop when the destination is reached."
)
_STOP = "Stop. The instruction destination is already reached."


def arrival_forward(points: list[tuple[float, float, float]], hop: int, start_forward: tuple[float, float, float]) -> tuple[float, float, float]:
    """与搜索相同：第一跳用出生朝向，之后用从上一个搜索点指向当前点。"""

    if hop <= 0:
        return start_forward
    return _direction(points[hop - 1], points[hop])


def peak_by_id(peaks: list[Any], peak_ids: Any, hop: int) -> Any | None:
    """用搜索时记下的峰下标取当前 CWP 列表里的同一个峰。"""

    if not isinstance(peak_ids, list) or hop + 1 >= len(peak_ids) or peak_ids[hop + 1] is None:
        return None
    saved = int(peak_ids[hop + 1])
    for point in peaks:
        if int(point.index) == saved:
            return point
    return None


def _same_ray(compact: dict[str, Any], spec: dict[str, Any]) -> bool:
    return math.isclose(float(compact["d"]), float(spec["d"]), abs_tol=0.01) and math.isclose(
        float(compact["deg"]), float(spec["deg"]), abs_tol=0.1
    )


def peak_by_spec(peaks: list[Any], choices: Any, hop: int) -> Any | None:
    """按搜索记下的 {i, d, deg} 取峰。下标变了但距离和角度相同也算同一条射线。"""

    if not isinstance(choices, list) or hop + 1 >= len(choices) or not isinstance(choices[hop + 1], dict):
        return None
    spec = choices[hop + 1]
    if "i" not in spec or "d" not in spec or "deg" not in spec:
        return None
    saved = int(spec["i"])
    moved = None
    for point in peaks:
        compact = point.compact()
        if not _same_ray(compact, spec):
            continue
        if int(point.index) == saved:
            return point
        if moved is None:
            moved = point
    return moved


def match_peak_snapped(points: list[Any], origin: tuple[float, float, float], forward: tuple[float, float, float], target: tuple[float, float, float], sim: Any, *, snap_m: float = SNAP_M) -> Any | None:
    """先按搜索那样吸到导航网格，再和保存的坐标比较。"""

    from .discrete_search import _snap

    best = None
    best_distance = snap_m
    for point in points:
        world = body_to_world(origin, forward, point.forward_m, point.left_m)
        snapped = _snap(sim, world)
        if snapped is None:
            continue
        distance = horizontal(snapped, target)
        if distance > snap_m:
            continue
        if best is None or distance < best_distance or (math.isclose(distance, best_distance) and point.index < best.index):
            best = point
            best_distance = distance
    return best


def match_peak(points: list[Any], origin: tuple[float, float, float], forward: tuple[float, float, float], target: tuple[float, float, float], *, snap_m: float = SNAP_M) -> Any | None:
    """离目标最近、且不超过 snap_m 的峰。"""

    best = None
    best_distance = snap_m
    for point in points:
        world = body_to_world(origin, forward, point.forward_m, point.left_m)
        distance = horizontal(world, target)
        if distance > snap_m:
            continue
        if best is None or distance < best_distance or (math.isclose(distance, best_distance) and point.index < best.index):
            best = point
            best_distance = distance
    return best


def waypoint_request(*, instruction: str, step: int, history: list[dict[str, Any]], points: list[Any], image_name: str, label: str, sample_id: str, ne: float) -> dict[str, Any]:
    criteria: dict[str, str] = {}
    ordered = sorted(points, key=lambda point: point.index)
    for point in ordered:
        compact = point.compact()
        criteria[str(point.index)] = (
            f"d={compact['d']:.2f} deg={compact['deg']:.1f} "
            f"f={compact['f']:.2f} l={compact['l']:.2f} s={compact['s']:.4f} v={compact['v']}"
        )
    criteria["stop"] = _STOP
    state: dict[str, Any] = {"instruction": instruction, "step": step}
    if history:
        state["history"] = history
    return {
        "id": sample_id,
        "state": state,
        "questions": {
            "waypoint": {
                "type": "choice",
                "instructions": _WAYPOINT,
                "criteria": criteria,
            },
        },
        "images": [image_name],
        "targets": {"waypoint": {"label": label}},
        "ne": ne,
        "weight": ne,
    }


def trainable(row: dict[str, Any], max_remaining_m: float = 3.0) -> bool:
    return exec_within(row, max_remaining_m)


def export_split(
    *,
    paths: Path,
    data_dir: Path,
    split: str,
    gpu: int,
    max_remaining_m: float = 3.0,
    include_all: bool = False,
    rematch_unmatched: bool = False,
    list_unmatched: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> dict[str, int]:
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["CWP_BATCH_RENDER"] = "1"
    from ..habitat_eval import _uint8_rgb, open_env
    from ..rgbd_cwp import RGBDWaypointGenerator
    from .discrete_search import _place, measure_geodesic

    rows = [json.loads(line) for line in paths.read_text(encoding="utf-8").splitlines() if line.strip()]
    chosen = rows if include_all else [row for row in rows if trainable(row, max_remaining_m)]
    images = data_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    jsonl_path = data_dir / "cwp_sft.jsonl"
    done_path = data_dir / ("rematch_done.txt" if rematch_unmatched else "export_done.txt")
    unmatched_path = data_dir / (f"unmatched-rank{rank}.jsonl" if world_size > 1 else "unmatched.jsonl")
    done = {line.strip() for line in done_path.read_text(encoding="utf-8").splitlines() if line.strip()} if done_path.is_file() else set()
    chosen, skipped_done = _shard_pending(chosen, done, rank, world_size)
    stats = {
        "trajectories": len(chosen),
        "written": 0,
        "unmatched": 0,
        "stop": 0,
        "skipped_done": skipped_done,
        "rematched": 0,
        "rank": rank,
    }
    env, _turn, _step, _max_steps = open_env(
        data_dir / f"habitat-{rank}",
        100000,
        split,
        rank=0,
        world_size=1,
    )
    try:
        index = {
            (episode.scene_id.split("/")[-2], int(episode.episode_id)): episode
            for episode in list(env.episodes)
        }
        generator = RGBDWaypointGenerator("cuda:0")
        lock_path = data_dir / "export.lock"
        for row in chosen:
            identity = f"{row['scene_id']}_{int(row['episode_id'])}"
            if identity in done:
                stats["skipped_done"] += 1
                continue
            episode = index.get((str(row["scene_id"]), int(row["episode_id"])))
            if episode is None:
                stats["unmatched"] += 1
                continue
            env._env.current_episode = episode
            if env._env.reset() is None:
                stats["unmatched"] += 1
                continue
            instruction = episode.instruction.instruction_text
            goal = tuple(float(value) for value in episode.goals[0].position)
            points = [tuple(float(value) for value in point) for point in row["search_points"]]
            peak_ids = row.get("peak_ids")
            choices = row.get("choices")
            ne = round(float(row["exec_remaining_m"]), 3)
            history: list[dict[str, Any]] = []
            sim = env._env.sim
            start_forward = _agent_pose(sim)[1]
            for hop, origin in enumerate(points):
                nxt = points[hop + 1] if hop + 1 < len(points) else None
                forward = arrival_forward(points, hop, start_forward)
                _place_forward(sim, origin, forward)
                remaining = measure_geodesic(sim.pathfinder, origin, goal)
                raw, front, _timings = generator.predict(sim)
                peaks = coerce_points(list(raw))
                here = _agent_pose(sim)
                label = None
                chosen_point = None
                if math.isfinite(remaining) and remaining <= STOP_M and (nxt is None or hop == len(points) - 1):
                    if rematch_unmatched:
                        break
                    label = "stop"
                elif nxt is not None:
                    legacy = match_peak(peaks, here[0], here[1], nxt)
                    if rematch_unmatched:
                        if legacy is not None:
                            compact = legacy.compact()
                            history.append({"i": int(compact["i"]), "d": compact["d"], "deg": compact["deg"]})
                            continue
                        chosen_point = match_peak_snapped(peaks, here[0], here[1], nxt, sim)
                        if chosen_point is None:
                            stats["unmatched"] += 1
                            continue
                        label = str(chosen_point.index)
                        _append_sample(
                            jsonl_path,
                            images,
                            lock_path,
                            _uint8_rgb(front),
                            lambda sample_id, image_name, label=label: waypoint_request(
                                instruction=instruction,
                                step=len(history),
                                history=history,
                                points=peaks,
                                image_name=image_name,
                                label=label,
                                sample_id=sample_id,
                                ne=ne,
                            ),
                        )
                        stats["written"] += 1
                        stats["rematched"] += 1
                        continue
                    elif list_unmatched:
                        chosen_point = legacy
                    elif isinstance(choices, list):
                        chosen_point = peak_by_spec(peaks, choices, hop)
                    elif peak_ids is not None:
                        chosen_point = peak_by_id(peaks, peak_ids, hop)
                    else:
                        chosen_point = legacy
                    if chosen_point is None:
                        stats["unmatched"] += 1
                        if list_unmatched:
                            _append_jsonl(
                                unmatched_path,
                                {
                                    "scene_id": row["scene_id"],
                                    "episode_id": int(row["episode_id"]),
                                    "hop": hop,
                                },
                            )
                        continue
                    label = str(chosen_point.index)
                else:
                    continue
                if list_unmatched:
                    stats["written"] += 1
                    if label == "stop":
                        stats["stop"] += 1
                        break
                    compact = chosen_point.compact()
                    history.append({"i": int(compact["i"]), "d": compact["d"], "deg": compact["deg"]})
                    continue
                _append_sample(
                    jsonl_path,
                    images,
                    lock_path,
                    _uint8_rgb(front),
                    lambda sample_id, image_name, label=label: waypoint_request(
                        instruction=instruction,
                        step=len(history),
                        history=history,
                        points=peaks,
                        image_name=image_name,
                        label=label,
                        sample_id=sample_id,
                        ne=ne,
                    ),
                )
                stats["written"] += 1
                if label == "stop":
                    stats["stop"] += 1
                    break
                compact = chosen_point.compact()
                history.append({"i": int(compact["i"]), "d": compact["d"], "deg": compact["deg"]})
            with done_path.open("a", encoding="utf-8") as stream:
                stream.write(identity + "\n")
            print(f"{identity} wrote={stats['written']}", flush=True)
    finally:
        env.close()
    stats_name = "rematch_stats.json" if rematch_unmatched else "stats.json"
    if world_size > 1:
        stats_name = stats_name.replace(".json", f"-rank{rank}.json")
    (data_dir / stats_name).write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def _place_forward(sim: Any, position: tuple[float, float, float], forward: tuple[float, float, float]) -> None:
    from ..rgbd_cwp import rotation_from_forward
    from .discrete_search import _place

    _place(sim, position, rotation_from_forward(forward))


def _agent_pose(sim: Any) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    from ..rgbd_cwp import forward_from_rotation
    from .discrete_search import _point

    state = sim.get_agent_state()
    return _point(state.position), _point(forward_from_rotation(state.rotation))


def _shard_pending(
    rows: list[dict[str, Any]],
    done: set[str],
    rank: int,
    world_size: int,
) -> tuple[list[dict[str, Any]], int]:
    pending = []
    skipped = 0
    for row in rows:
        identity = f"{row['scene_id']}_{int(row['episode_id'])}"
        if identity in done:
            skipped += 1
            continue
        pending.append(row)
    if world_size <= 1:
        return pending, skipped
    scenes = sorted({str(row["scene_id"]) for row in pending})
    mine = set(scenes[rank::world_size])
    return [row for row in pending if str(row["scene_id"]) in mine], skipped


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _append_sample(jsonl_path: Path, images: Path, lock_path: Path, rgb: Any, build: Any) -> None:
    import fcntl

    from PIL import Image

    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        serial = _count_lines(jsonl_path) + 1
        image_name = f"{serial:07d}.jpg"
        sample_id = f"cwp_{serial:07d}"
        Image.fromarray(rgb).save(images / image_name, quality=90)
        request = build(sample_id, image_name)
        with jsonl_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(request, ensure_ascii=False) + "\n")


def _count_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="把成功搜索轨迹导出成选点 JSONL")
    parser.add_argument("--paths", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-remaining", type=float, default=3.0)
    parser.add_argument("--all", action="store_true", help="不按剩余距离筛选，转换名单里的全部轨迹")
    parser.add_argument("--rematch-unmatched", action="store_true", help="只把原先没对上的跳按吸附后的坐标重新写入，已匹配的样本不动")
    parser.add_argument("--list-unmatched", action="store_true", help="只按世界坐标重放，把对不上的跳写入 unmatched.jsonl，不写训练样本")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    args = parser.parse_args(argv)
    stats = export_split(
        paths=Path(args.paths),
        data_dir=Path(args.data_dir),
        split=args.split,
        gpu=args.gpu,
        max_remaining_m=args.max_remaining,
        include_all=args.all or args.rematch_unmatched,
        rematch_unmatched=args.rematch_unmatched,
        list_unmatched=args.list_unmatched,
        rank=args.rank,
        world_size=args.world_size,
    )
    print(json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
