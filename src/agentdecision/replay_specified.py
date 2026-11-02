"""按搜索记录里的指定峰走 val_unseen，不调用 Intern-Decision 选点。

每跳目标优先用 command_points（和测试同一套机体投影），没有就用 search_points。
执行器和 habitat_eval 相同：15° 转、0.25 m 步、每段最多 1 m。
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from .habitat_eval import (
    _apply_actions,
    _progress_rows,
    _write_result,
    open_env,
)
from .waypoint_exec import STOP, cap_forward_actions, plan_waypoint_actions

_ARRIVE_M = 0.20


def _load_paths(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (str(row["scene_id"]), int(row["episode_id"]))
        rows[key] = row
    return rows


def _targets(row: dict[str, Any]) -> list[tuple[float, float, float]]:
    points = row.get("command_points") or row.get("search_points") or []
    hops = []
    for item in points[1:]:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        hops.append((float(item[0]), float(item[1]), float(item[2])))
    return hops


def _horizontal(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    return math.hypot(left[0] - right[0], left[2] - right[2])


def _pose(env: Any, forward_from_rotation: Any) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    state = env._env.sim.get_agent_state()
    position = (float(state.position[0]), float(state.position[1]), float(state.position[2]))
    forward = tuple(float(value) for value in forward_from_rotation(state.rotation))
    return position, forward


def _distance_to_goal(env: Any) -> float:
    value = float(env.get_metrics()["distance_to_goal"])
    return value if math.isfinite(value) else math.inf


def _walk_target(
    env: Any,
    target: tuple[float, float, float],
    *,
    turn_deg: float,
    step_m: float,
    max_steps: int,
    steps: int,
    forward_from_rotation: Any,
    nearest: list[float],
) -> tuple[bool, int, bool]:
    collided = False
    nearest[0] = min(nearest[0], _distance_to_goal(env))
    while steps < max_steps:
        position, forward = _pose(env, forward_from_rotation)
        remain = _horizontal(position, target)
        if remain <= _ARRIVE_M:
            return False, steps, collided
        actions = cap_forward_actions(
            plan_waypoint_actions(forward, position, target, max(remain, step_m), turn_deg=turn_deg, step_m=step_m)
        )
        if not actions:
            return False, steps, collided
        done, steps, moved, hit, forwarded = _apply_actions(env, actions, steps, max_steps)
        nearest[0] = min(nearest[0], _distance_to_goal(env))
        collided = collided or hit
        if done:
            return True, steps, collided
        if hit or (forwarded and moved < 1e-3):
            return False, steps, True
    return False, steps, collided


def run_replay(
    *,
    env: Any,
    paths: dict[tuple[str, int], dict[str, Any]],
    output: Path,
    turn_deg: float,
    step_m: float,
    max_steps: int,
) -> None:
    import quaternion

    def forward_from_rotation(rotation: Any) -> np.ndarray:
        matrix = quaternion.as_rotation_matrix(rotation)
        forward = -np.asarray(matrix[:, 2], dtype=np.float64)
        forward[1] = 0.0
        norm = float(np.linalg.norm(forward))
        if norm < 1e-6:
            return np.array([0.0, 0.0, -1.0], dtype=np.float64)
        return forward / norm

    progress_path = output / "progress.json"
    done_keys = {(row["scene_id"], int(row["episode_id"])) for row in _progress_rows(progress_path)}
    while env.is_running:
        observation = env.reset()
        if not env.is_running or observation is None:
            break
        episode = env.get_current_episode()
        scene_id = episode.scene_id.split("/")[-2]
        episode_id = int(episode.episode_id)
        identity = f"{scene_id}_{episode_id}"
        key = (scene_id, episode_id)
        if key in done_keys:
            continue
        row = paths.get(key)
        hops = _targets(row) if row is not None else []
        done = False
        steps = 0
        hops_done = 0
        collided = False
        missing = row is None or not hops
        nearest = [_distance_to_goal(env)]
        for target in hops:
            done, steps, hit = _walk_target(
                env,
                target,
                turn_deg=turn_deg,
                step_m=step_m,
                max_steps=max_steps,
                steps=steps,
                forward_from_rotation=forward_from_rotation,
                nearest=nearest,
            )
            hops_done += 1
            collided = collided or hit
            if done or steps >= max_steps or hit:
                break
        if not done and steps < max_steps:
            done, steps, _moved, _hit, _forwarded = _apply_actions(env, [STOP], steps, max_steps)
        nearest[0] = min(nearest[0], _distance_to_goal(env))
        metrics = env.get_metrics()
        record = {
            "scene_id": scene_id,
            "episode_id": episode_id,
            "success": float(metrics["success"]),
            "spl": float(metrics["spl"]),
            "ne": float(metrics["distance_to_goal"]),
            "os": float(nearest[0] < 3.0),
            "oracle_ne": nearest[0],
            "steps": steps,
            "hops": hops_done,
            "specified_hops": len(hops),
            "search_reached": None if row is None else bool(row.get("search_reached")),
            "exec_reached": None if row is None else bool(row.get("exec_reached")),
            "exec_remaining_m": None if row is None else row.get("exec_remaining_m"),
            "peak_ids": None if row is None else row.get("peak_ids"),
            "choices": None if row is None else row.get("choices"),
            "collided": collided,
            "missing_path": missing,
            "step_limit": steps >= max_steps and not done,
        }
        with progress_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        _write_result(output)
        print(
            f"{identity} SR={record['success']:.0f} SPL={record['spl']:.3f} "
            f"NE={record['ne']:.3f} hops={hops_done}/{len(hops)} "
            f"exec_reached={record['exec_reached']}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="按 paths.jsonl 指定峰重放 val_unseen")
    parser.add_argument("--paths", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="0 表示全部指定轨迹")
    parser.add_argument("--only-exec-reached", action="store_true")
    parser.add_argument("--exclude-progress", default="", help="跳过这份 progress.json 里已经有的 episode")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    path_file = Path(args.paths)
    paths = _load_paths(path_file)
    keys = list(paths)
    if args.only_exec_reached:
        keys = [key for key in keys if bool(paths[key].get("exec_reached"))]
    if args.exclude_progress:
        skipped = {(row["scene_id"], int(row["episode_id"])) for row in _progress_rows(Path(args.exclude_progress))}
        keys = [key for key in keys if key not in skipped]
    if args.limit > 0:
        keys = keys[: args.limit]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    env, turn_deg, step_m, max_steps = open_env(
        output=output,
        max_episodes=100000,
        split=args.split,
        episode_keys=keys,
    )
    try:
        run_replay(
            env=env,
            paths=paths,
            output=output,
            turn_deg=turn_deg,
            step_m=step_m,
            max_steps=max_steps,
        )
    finally:
        env.close()
    result = json.loads((output / "result.json").read_text(encoding="utf-8")) if (output / "result.json").is_file() else {}
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
