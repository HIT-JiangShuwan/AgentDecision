"""第 0 轮只跟着 gt 轨迹走，不调用 Jev。每个 worker turn 写一条官方 JSONL。"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..candidates import body_to_world, coerce_points
from ..habitat_eval import STOP, _apply_actions, _uint8_rgb, open_env
from ..jev import build_request
from ..memory import EpisodeMemory
from ..schema import Observation
from ..waypoint_exec import cap_forward_actions, plan_waypoint_actions
from .expert import ExpertLabel, label_pose
from .topdown import FloorMaps, label_font, render_floor

_GT = "/data/yinxin/VLN-CE/data/datasets/R2R_VLNCE_v1-3_preprocessed/{split}/{split}_gt.json.gz"
_RXR_GT = "/data/yinxin/VLN-CE/data/datasets/RxR_VLNCE_v0/{split}/{split}_guide_gt.json.gz"
INCLUDE_CLAUSE = False
# 这些字段能对上具体 episode 或世界坐标，不能进训练样本。
_PRIVATE_STATE = frozenset({
    "episode", "episode_id", "scene_id", "scene", "pose", "position", "goal",
    "clause", "clauses_left", "selected", "avoid",
})


def load_gt(split: str, dataset: str = "r2r") -> dict[str, Any]:
    path = _RXR_GT if (dataset or "r2r").strip().lower() == "rxr" else _GT
    with gzip.open(path.format(split=split), "rt", encoding="utf-8") as stream:
        return json.load(stream)


def collect_split(
    *,
    split: str,
    output: Path,
    rank: int,
    world_size: int,
    limit: int | None,
) -> int:
    gt = load_gt(split)
    shard = output / split / f"shard-{rank}"
    shard.mkdir(parents=True, exist_ok=True)
    media = output / "images"
    media.mkdir(parents=True, exist_ok=True)
    jsonl_path = shard / f"{split}.jsonl"
    side_path = shard / f"{split}.side.jsonl"
    done_path = shard / "done.txt"
    review_dir = output / "review_topdown" / split
    review_dir.mkdir(parents=True, exist_ok=True)
    font = label_font()
    floor_maps: dict[str, FloorMaps] = {}
    finished = _finished_episodes(done_path)
    _drop_open(output, jsonl_path, side_path, shard / "open_ids.txt")
    env, turn_deg, step_m, max_steps = open_env(shard, 100000, split)
    ranked = list(env.episodes)
    if limit is not None:
        ranked = ranked[:limit]
    env.episodes = [
        episode
        for index, episode in enumerate(ranked)
        if index % world_size == rank
        and f"{episode.scene_id.split('/')[-2]}_{int(episode.episode_id)}" not in finished
    ]
    env.total_episodes = len(env.episodes)
    env._current_episode_index = 0
    print(f"rank {rank} pending={len(env.episodes)} finished={len(finished)}", flush=True)
    generator, forward_from_rotation = _generator()
    memory = EpisodeMemory(shard / "memory.json")
    written = _count_lines(jsonl_path)
    open_ids = shard / "open_ids.txt"
    try:
        while env.is_running:
            observation = env.reset()
            if not env.is_running or observation is None:
                break
            episode = env.get_current_episode()
            scene_id = episode.scene_id.split("/")[-2]
            episode_id = int(episode.episode_id)
            instruction = episode.instruction.instruction_text
            row = gt.get(str(episode_id))
            if row is None:
                continue
            locations = row["locations"]
            goal = tuple(float(value) for value in episode.goals[0].position)
            identity = f"{scene_id}_{episode_id}"
            memory.reset("", instruction)
            open_ids.write_text("", encoding="utf-8")
            done = False
            steps = 0
            decision = 0
            sim = env._env.sim
            floors = floor_maps.get(scene_id)
            if floors is None:
                floors = FloorMaps(sim)
                floor_maps[scene_id] = floors
            while not done and steps < max_steps:
                raw_points, front, _timings = generator.predict(sim)
                points = coerce_points(raw_points)
                state = sim.get_agent_state()
                position = tuple(float(value) for value in state.position)
                forward = tuple(float(value) for value in forward_from_rotation(state.rotation))
                if not points:
                    done, steps, _moved, _collided, _forwarded = _apply_actions(
                        env, [2, 2], steps, max_steps
                    )
                    continue
                worlds = []
                for point in points:
                    if position is None:
                        break
                    worlds.append((point.index, body_to_world(position, forward, point.forward_m, point.left_m)))
                label = label_pose(
                    locations=locations,
                    agent=position,
                    goal=goal,
                    worlds=worlds,
                    instruction=instruction,
                    geodesic=lambda left, right, sim=sim: _geodesic(sim, left, right),
                    include_clause=INCLUDE_CLAUSE,
                )
                if label.stop or label.index is not None:
                    sample_id = f"{split}_{rank}_{written:07d}"
                    image_path = (media / f"{sample_id}.jpg").resolve()
                    Image.fromarray(_uint8_rgb(front)).save(image_path, quality=90)
                    request = scrub_request(build_request(
                        state=_state(Observation(
                            episode_id="",
                            instruction=instruction,
                            step_id=decision,
                        ), memory, points),
                        points=points,
                        image_path=str(image_path),
                    ))
                    request["id"] = sample_id
                    request["targets"] = _targets(label)
                    topdown_rel = f"review_topdown/{split}/{sample_id}.jpg"
                    walkable, color = floors.get(position[1])
                    render_floor(
                        walkable=walkable,
                        color=color,
                        sim=sim,
                        locations=locations,
                        origin=position,
                        forward=forward,
                        markers=[(point.forward_m, point.left_m, point.index) for point in points],
                        chosen=None if label.stop else label.index,
                        stop=label.stop,
                        font=font,
                    ).save(output / topdown_rel, quality=90)
                    with jsonl_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(request, ensure_ascii=False) + "\n")
                    with side_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({
                            "id": sample_id,
                            "goal_distance_m": None if math.isinf(label.goal_distance_m) else round(label.goal_distance_m, 3),
                            "candidate_distance_m": label.candidate_distance_m,
                            "clause_index": label.clause_index,
                            "on_last_clause": label.on_last_clause,
                            "stop": label.stop,
                            "topdown": topdown_rel,
                        }, ensure_ascii=False) + "\n")
                    with open_ids.open("a", encoding="utf-8") as stream:
                        stream.write(sample_id + "\n")
                    written += 1
                decision += 1
                if label.stop:
                    done, steps, _moved, _collided, _forwarded = _apply_actions(env, [STOP], steps, max_steps)
                    break
                if label.index is None:
                    done, steps, _moved, _collided, _forwarded = _apply_actions(env, [2, 2], steps, max_steps)
                    continue
                chosen = next(point for point in points if point.index == label.index)
                world = body_to_world(position, forward, chosen.forward_m, chosen.left_m)
                actions = cap_forward_actions(plan_waypoint_actions(
                    forward, position, world, float(chosen.distance_m), turn_deg=turn_deg, step_m=step_m,
                ))
                done, steps, moved, collided, forwarded = _apply_actions(env, actions, steps, max_steps)
                compact = chosen.compact()
                memory.durable.setdefault("selected", []).append(
                    {"step": decision, "d": compact["d"], "deg": compact["deg"]}
                )
                memory.save()
                if not done and (collided or (forwarded and moved < 0.15)):
                    memory.add_failure(decision, chosen.index, "collision" if collided else "no_progress")
                elif forwarded:
                    memory.note_progress(moved)
            open_ids.write_text("", encoding="utf-8")
            with done_path.open("a", encoding="utf-8") as stream:
                stream.write(identity + "\n")
            print(f"rank {rank} steps={steps} decisions={decision} wrote={written}", flush=True)
    finally:
        env.close()
    return written


def _finished_episodes(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def scrub_request(request: dict[str, Any]) -> dict[str, Any]:
    """训练样本只留指令、历史和候选，不留 episode 或世界坐标。"""

    state = request.get("state")
    if isinstance(state, dict):
        request["state"] = {key: value for key, value in state.items() if key not in _PRIVATE_STATE}
    return request


def _count_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _drop_open(output: Path, jsonl_path: Path, side_path: Path, open_ids: Path) -> None:
    """上次中断的那一条 episode 还没记入 done.txt，把它的样本和图片删掉。"""

    if not open_ids.is_file():
        return
    drop = {line.strip() for line in open_ids.read_text(encoding="utf-8").splitlines() if line.strip()}
    open_ids.unlink()
    if not drop:
        return
    for path in (jsonl_path, side_path):
        if not path.is_file():
            continue
        kept = [
            line
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line)["id"] not in drop
        ]
        path.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
    for sample_id in drop:
        for folder in (output / "images", output / "review_topdown" / jsonl_path.stem):
            (folder / f"{sample_id}.jpg").unlink(missing_ok=True)


def _state(observation: Observation, memory: EpisodeMemory, points: list[Any]) -> dict[str, Any]:
    from ..agent import _state as agent_state

    return agent_state(observation, memory, points)


def _targets(label: ExpertLabel) -> dict[str, dict[str, str]]:
    waypoint = "stop" if label.stop else str(label.index)
    targets = {"waypoint": {"label": waypoint}}
    if INCLUDE_CLAUSE:
        targets = {"clause": {"label": label.clause}, **targets}
    return targets


def _geodesic(sim: Any, left: Any, right: Any) -> float:
    from .discrete_search import measure_geodesic

    return measure_geodesic(sim.pathfinder, left, right)


def _generator():
    from ..rgbd_cwp import RGBDWaypointGenerator, forward_from_rotation

    return RGBDWaypointGenerator("cuda:0"), forward_from_rotation


def merge_split(output: Path, split: str) -> dict[str, int]:
    """把各 rank 的 JSONL 合成一份，并核对俯视图和前景图。"""

    rows: list[str] = []
    sides: list[str] = []
    seen: set[str] = set()
    for path in sorted((output / split).glob("shard-*")):
        body = path / f"{split}.jsonl"
        side = path / f"{split}.side.jsonl"
        if body.is_file():
            rows.extend(line for line in body.read_text(encoding="utf-8").splitlines() if line.strip())
        if side.is_file():
            sides.extend(line for line in side.read_text(encoding="utf-8").splitlines() if line.strip())
    merged = output / f"{split}.jsonl"
    side_path = output / f"{split}.side.jsonl"
    merged.write_text(("\n".join(rows) + "\n") if rows else "", encoding="utf-8")
    side_path.write_text(("\n".join(sides) + "\n") if sides else "", encoding="utf-8")
    missing_topdown = 0
    bad_image = 0
    missing_target = 0
    for line in rows:
        row = json.loads(line)
        if row["id"] in seen:
            raise RuntimeError(f"重复样本 {row['id']}")
        seen.add(row["id"])
        targets = row.get("targets") or {}
        if "waypoint" not in targets:
            missing_target += 1
        image = Path(row["images"][0])
        if not image.is_file():
            bad_image += 1
        else:
            with Image.open(image) as handle:
                if handle.size != (224, 224):
                    bad_image += 1
    for line in sides:
        row = json.loads(line)
        if not (output / row["topdown"]).is_file():
            missing_topdown += 1
    if missing_target or bad_image or missing_topdown or len(rows) != len(sides):
        raise RuntimeError(
            f"{split} 核对失败 rows={len(rows)} sides={len(sides)} "
            f"targets={missing_target} images={bad_image} topdown={missing_topdown}"
        )
    finished = 0
    for path in (output / split).glob("shard-*/done.txt"):
        finished += _count_lines(path)
    return {"rows": len(rows), "episodes": finished}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="收集专家 worker turn")
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args(argv)
    if args.merge:
        stats = merge_split(Path(args.output), args.split)
        print(f"merged {args.split} {stats}", flush=True)
        return
    count = collect_split(
        split=args.split,
        output=Path(args.output),
        rank=args.rank,
        world_size=args.world_size,
        limit=args.limit,
    )
    print(f"rank {args.rank} wrote {count}", flush=True)


if __name__ == "__main__":
    main()
