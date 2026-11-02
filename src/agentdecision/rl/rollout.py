"""Habitat 里的一条轨迹。决策上限 120，停止门仍由 DecisionAgent 执行。

采样在 choose(request, temperature) 里。temperature 为 0 时由调用方做 argmax。
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from ..agent import AgentConfig, DecisionAgent
from ..backends import AdapterWaypointSource, DecisionModel
from ..habitat_eval import STOP, _apply_actions, _uint8_rgb, open_env
from ..schema import Observation
from ..waypoint_exec import LEFT, forced_turn_actions, plan_waypoint_actions
from .branch import CONTINUATION_TEMPERATURE, MAX_DECISIONS, select_anchors
from .snapshot import branch_reward, capture, navigation_outcome, ne_penalty, restore, step_penalty

Choose = Callable[[dict[str, Any], float], dict[str, Any]]
_PACKAGE_ROOT = Path(__file__).resolve().parents[3]
_PROTOCOL: Any = sys.stdout


class BridgeModel(DecisionModel):
    def __init__(self, choose: Choose) -> None:
        super().__init__()
        self.choose = choose
        self.temperature = 0.0
        self.last_response: dict[str, Any] = {}
        self.last_request: dict[str, Any] | None = None

    def predict(self, request: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        response = self.choose(request, self.temperature)
        self.last_response = response
        self.last_request = request
        return response


def probability_gap(response: dict[str, Any]) -> float:
    probs = (response.get("answers") or {}).get("waypoint", {}).get("probabilities") or {}
    values = sorted(float(value) for value in probs.values())
    if len(values) < 2:
        return 1.0
    return values[-1] - values[-2]


def response_from_labels(
    labels: dict[str, str],
    probabilities: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    answers = {}
    for field, label in labels.items():
        probs = {} if probabilities is None else dict(probabilities.get(field) or {})
        answers[field] = {
            "decision": label,
            "confidence": float(probs.get(label, 1.0)),
            "probabilities": probs,
        }
    return {"model": "policy", "answers": answers}


def geodesic(sim: Any, start: tuple[float, float, float], goal: tuple[float, float, float]) -> float:
    import habitat_sim

    path = habitat_sim.ShortestPath()
    path.requested_start = np.asarray(start, dtype=np.float32)
    path.requested_end = np.asarray(goal, dtype=np.float32)
    if not sim.pathfinder.find_path(path):
        return 1e6
    distance = float(path.geodesic_distance)
    if not math.isfinite(distance):
        return 1e6
    return distance


def run_episode(
    *,
    env: Any,
    agent: DecisionAgent,
    bridge: BridgeModel,
    generator: Any,
    forward_from_rotation: Any,
    instruction: str,
    identity: str,
    goal: tuple[float, float, float],
    turn_deg: float,
    step_m: float,
    max_steps: int,
    image_dir: Path,
    tag: str,
    temperature_at: Callable[[int], float],
    snaps: dict[str, dict[str, Any]],
    start: dict[str, Any] | None = None,
    before_decision: Callable[[tuple, tuple, list], None] | None = None,
    max_decisions: int = MAX_DECISIONS,
) -> dict[str, Any]:
    image_dir.mkdir(parents=True, exist_ok=True)
    agent.reset(identity, instruction)
    sim = env._env.sim
    if start is not None:
        restore(sim, agent.memory, start)
        steps = int(start["steps"])
        decisions = int(start["decisions"])
        path_length = float(start["path_length_m"])
        geo_start = float(start["geo_start"])
    else:
        steps = 0
        decisions = 0
        path_length = 0.0
        position = tuple(float(value) for value in sim.get_agent_state().position)
        geo_start = geodesic(sim, position, goal)
    made = 0
    called_stop = False
    views: list[dict[str, Any]] = []
    done = False
    while not done and steps < max_steps and decisions < max_decisions:
        if agent.memory is not None and agent.memory.failure_streak >= 3:
            done, steps, moved, collided, _forwarded = _apply_actions(
                env, forced_turn_actions(turn_deg), steps, max_steps
            )
            path_length += moved
            agent.note_forced_turn(moved, collided)
            continue
        points, front, _timings = generator.predict(sim)
        position = tuple(float(value) for value in sim.get_agent_state().position)
        forward = tuple(float(value) for value in forward_from_rotation(sim.get_agent_state().rotation))
        if not points:
            done, steps, moved, _collided, _forwarded = _apply_actions(env, [LEFT, LEFT], steps, max_steps)
            path_length += moved
            continue
        image_path = (image_dir / f"{tag}_{decisions}.jpg").resolve()
        Image.fromarray(_uint8_rgb(front)).save(image_path, quality=90)
        if before_decision is not None:
            before_decision(position, forward, points)
        snap_id = f"{tag}_{decisions}"
        snaps[snap_id] = capture(
            sim,
            agent.memory,
            path_length_m=path_length,
            steps=steps,
            decisions=decisions,
            geo_start=geo_start,
        )
        here_geo = geodesic(sim, position, goal)
        bridge.temperature = float(temperature_at(made))
        decision = agent.step(
            Observation(
                episode_id=identity,
                instruction=instruction,
                step_id=decisions,
                rgb_path=str(image_path),
                position=position,
                forward=forward,
                points=points,
                scene_id=identity.rsplit("_", 1)[0],
            )
        )
        views.append(
            {
                "snap_id": snap_id,
                "decision_index": decisions,
                "geo_m": here_geo,
                "gap": probability_gap(bridge.last_response),
                "stop": bool(decision.stop),
                "hold": bool(decision.hold),
                "clause": decision.clause,
                "index": decision.index,
                "request": agent.last_request,
            }
        )
        decisions += 1
        made += 1
        if decision.hold:
            continue
        if decision.stop:
            called_stop = True
            done, steps, moved, _collided, _forwarded = _apply_actions(env, [STOP], steps, max_steps)
            path_length += moved
            break
        actions = plan_waypoint_actions(
            forward,
            position,
            decision.world or position,
            float(decision.distance_m or step_m),
            turn_deg=turn_deg,
            step_m=step_m,
            max_distance_m=1.0,
        )
        done, steps, moved, collided, forwarded = _apply_actions(env, actions, steps, max_steps)
        path_length += moved
        if not done and (collided or (forwarded and moved < 0.15)):
            angle = None if decision.angle_ccw_rad is None else math.degrees(decision.angle_ccw_rad) % 360.0
            reason = "collision" if collided else "no_progress"
            agent.record_failure(decision.index, reason, angle)
        elif forwarded:
            agent.note_progress(moved)
    end = tuple(float(value) for value in sim.get_agent_state().position)
    outcome = navigation_outcome(
        called_stop=called_stop,
        geo_end_m=geodesic(sim, end, goal),
        geo_start_m=geo_start,
        path_length_m=path_length,
        height_delta_m=float(end[1]) - float(goal[1]),
    )
    rejected = 0
    if agent.memory is not None:
        rejected = sum(1 for row in agent.memory.durable.get("failures") or [] if row.get("reason") == "rejected-stop")
    return {
        "steps": steps,
        "decisions": decisions,
        "called_stop": called_stop,
        "rejected_stops": rejected,
        "geo_end_m": geodesic(sim, end, goal),
        "geo_start_m": geo_start,
        "path_length_m": path_length,
        "views": views,
        **outcome,
    }


def reward_from_result(result: dict[str, Any], geo_anchor_m: float | None = None) -> float:
    return branch_reward(
        success=float(result["success"]),
        spl=float(result["spl"]),
        geo_end_m=float(result["geo_end_m"]),
        steps=int(result["steps"]),
        called_stop=bool(result.get("called_stop")),
        geo_anchor_m=geo_anchor_m,
    )


def main(argv: list[str] | None = None) -> None:
    """Habitat 子进程。父进程负责采样；这里只存快照和执行门之后的动作。"""

    import argparse

    parser = argparse.ArgumentParser()
    global _PROTOCOL
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument('--rxr-lang', choices=('en', 'hi', 'te', 'all'), default='en')
    parser.add_argument('--anchors-per-episode', type=int, default=4)
    parser.add_argument('--max-decisions', type=int, default=MAX_DECISIONS)
    args = parser.parse_args(argv)
    if args.anchors_per_episode < 1 or args.max_decisions < 1:
        raise ValueError('anchors-per-episode 和 max-decisions 必须大于 0')
    _PROTOCOL = sys.stdout
    sys.stdout = sys.stderr
    os.environ.setdefault("MAGNUM_LOG", "quiet")
    os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    from ..rgbd_cwp import RGBDWaypointGenerator, forward_from_rotation

    generator = RGBDWaypointGenerator("cuda:0")
    snaps: dict[str, dict[str, Any]] = {}
    pending: dict[str, Any] = {}
    holder: dict[str, Any] = {"dataset": "", "split": "", "env": None, "turn_deg": 15.0, "step_m": 0.25, "max_steps": 500}

    def ensure_split(dataset: str, split: str) -> None:
        if holder["dataset"] == dataset and holder["split"] == split and holder["env"] is not None:
            return
        if holder["env"] is not None:
            snaps.clear()
            holder["env"].close()
        env, turn_deg, step_m, max_steps = open_env(
            output / dataset / split, 100000, split, dataset=dataset, rxr_lang=args.rxr_lang
        )
        holder.update(dataset=dataset, split=split, env=env, turn_deg=turn_deg, step_m=step_m, max_steps=max_steps)

    def choose(request: dict[str, Any], temperature: float) -> dict[str, Any]:
        _send({"cmd": "score", "request": request, "temperature": temperature})
        reply = _recv()
        if "response" not in reply:
            raise RuntimeError(f"采样应答缺少 response: {reply}")
        if "anchor_logprob" not in pending:
            pending["anchor_logprob"] = float(reply.get("old_logprob", 0.0))
            pending["anchor_label"] = reply.get("label")
            pending["anchor_request"] = request
        return reply["response"]

    bridge = BridgeModel(choose)
    agent = DecisionAgent(
        AdapterWaypointSource(),
        bridge,
        AgentConfig(
            memory_root=output / "memory",
            skills_root=_PACKAGE_ROOT / "skills",
            include_images=True,
            persist_memory=False,
        ),
    )
    _send({"cmd": "ready", "episodes": []})
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            message = json.loads(line)
            command = message.get("cmd")
            if command == "close":
                break
            if command not in {"greedy", "branch"}:
                _send({"cmd": "error", "error": f"未知命令 {command}"})
                continue
            dataset = str(message.get('dataset') or 'r2r')
            if dataset not in {'r2r', 'rxr'}:
                raise ValueError(f'不支持的数据集: {dataset}')
            ensure_split(dataset, str(message.get("split") or holder["split"] or args.split))
            env = holder["env"]
            turn_deg = holder["turn_deg"]
            step_m = holder["step_m"]
            max_steps = holder["max_steps"]
            episode = _find_episode(env, message["scene_id"], int(message["episode_id"]))
            env._env.current_episode = episode
            if env._env.reset() is None:
                _send({"cmd": "error", "error": "无法重置 episode"})
                continue
            goal = tuple(float(value) for value in episode.goals[0].position)
            identity = f"{message['scene_id']}_{int(message['episode_id'])}"
            if command == "greedy":
                snaps.clear()
                result = run_episode(
                    env=env,
                    agent=agent,
                    bridge=bridge,
                    generator=generator,
                    forward_from_rotation=forward_from_rotation,
                    instruction=episode.instruction.instruction_text,
                    identity=identity,
                    goal=goal,
                    turn_deg=turn_deg,
                    step_m=step_m,
                    max_steps=max_steps,
                    image_dir=output / "images",
                    tag=f'{dataset}_{identity}',
                    temperature_at=lambda _index: 0.0,
                    snaps=snaps,
                    max_decisions=args.max_decisions,
                )
                anchors = select_anchors(result["views"], k=args.anchors_per_episode)
                _send(
                    {
                        "cmd": "episode_done",
                        "success": result["success"],
                        "spl": result["spl"],
                        "rejected_stops": result["rejected_stops"],
                        "anchors": [
                            {
                                "snap_id": result["views"][index]["snap_id"],
                                "geo_m": result["views"][index]["geo_m"],
                            }
                            for index in anchors
                        ],
                    }
                )
                continue
            snap = snaps[str(message["snap_id"])]
            pending.clear()
            calls = {"n": 0}

            def scheduled(_index: int, _calls=calls) -> float:
                temperature = 1.0 if _calls["n"] == 0 else CONTINUATION_TEMPERATURE
                _calls["n"] += 1
                return temperature

            result = run_episode(
                env=env,
                agent=agent,
                bridge=bridge,
                generator=generator,
                forward_from_rotation=forward_from_rotation,
                instruction=episode.instruction.instruction_text,
                identity=identity,
                goal=goal,
                turn_deg=turn_deg,
                step_m=step_m,
                max_steps=max_steps,
                image_dir=output / "images",
                tag=f"{message['snap_id']}_g{int(message['group_index'])}",
                temperature_at=scheduled,
                snaps=snaps,
                start=snap,
                max_decisions=args.max_decisions,
            )
            for key in list(snaps):
                if key.startswith(f"{message['snap_id']}_g{int(message['group_index'])}_"):
                    del snaps[key]
            _send(
                {
                    "cmd": "branch_done",
                    "reward": reward_from_result(result, geo_anchor_m=message.get("geo_m")),
                    "success": result["success"],
                    "spl": result["spl"],
                    "geo_end_m": result["geo_end_m"],
                    "steps": result["steps"],
                    "ne_penalty": ne_penalty(float(result["geo_end_m"])),
                    "step_penalty": step_penalty(int(result["steps"])),
                    "rejected_stops": result["rejected_stops"],
                    "old_logprob": pending.get("anchor_logprob", 0.0),
                    "label": pending.get("anchor_label"),
                    "request": pending.get("anchor_request"),
                }
            )
    finally:
        if holder["env"] is not None:
            holder["env"].close()


def _find_episode(env: Any, scene_id: str, episode_id: int) -> Any:
    for episode in env.episodes:
        if episode.scene_id.split("/")[-2] == scene_id and int(episode.episode_id) == episode_id:
            return episode
    raise KeyError(f"没有 {scene_id}_{episode_id}")


def _send(payload: dict[str, Any]) -> None:
    _PROTOCOL.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _PROTOCOL.flush()


def _recv() -> dict[str, Any]:
    line = sys.stdin.readline()
    if not line:
        raise RuntimeError("训练进程已关闭")
    return json.loads(line)


if __name__ == "__main__":
    main()
