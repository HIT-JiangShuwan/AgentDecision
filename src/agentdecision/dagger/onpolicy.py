"""在训练场景上用当前策略走路，测地专家给 (clause, waypoint) 打标签。

第一轮以 beta 的概率执行专家动作。离开 gt 折线 1 米时，专家改为回到目标的候选。
停止标签用 1.5 米，比 Habitat 的 3 米成功半径更紧。留出场景不采集。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from ..agent import AgentConfig, DecisionAgent
from ..backends import AdapterWaypointSource
from ..candidates import body_to_world, coerce_points
from ..habitat_eval import JevWorker, open_env
from ..rl.holdout import HOLDOUT_SCENES
from ..rl.rollout import BridgeModel, response_from_labels, run_episode
from .collect import _geodesic, load_gt
from .expert import label_pose

_PACKAGE_ROOT = Path(__file__).resolve().parents[3]
OFF_PATH_M = 1.0
STOP_M = 1.5


class _Beta:
    def __init__(self, worker: JevWorker, beta: float, rng: random.Random) -> None:
        self.worker = worker
        self.beta = beta
        self.rng = rng
        self.expert: dict[str, Any] | None = None

    def __call__(self, request: dict[str, Any], _temperature: float) -> dict[str, Any]:
        response = self.worker.predict(request)
        if self.expert is not None and self.rng.random() < self.beta:
            return self.expert
        return response


def mix_equal(dagger: Path, original: Path, dest: Path, *, seed: int = 42) -> int:
    """两边各取同样条数。较短的一边全部保留。"""

    left = [line for line in dagger.read_text(encoding="utf-8").splitlines() if line.strip()]
    right = [line for line in original.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not left or not right:
        raise ValueError("混合的两边都不能是空的")
    rng = random.Random(seed)
    count = min(len(left), len(right))
    rows = rng.sample(left, count) + rng.sample(right, count)
    rng.shuffle(rows)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows)


def _expert_response(label: Any, allowed: set[str]) -> dict[str, Any] | None:
    if label.clause not in {"continue", "done"}:
        return None
    key = "stop" if label.stop else None if label.index is None else str(label.index)
    if key is None or key not in allowed:
        return None
    return response_from_labels({"clause": label.clause, "waypoint": key})


def collect_onpolicy(
    *,
    output: Path,
    beta: float,
    limit: int | None,
    rank: int,
    world_size: int,
    seed: int,
) -> int:
    output.mkdir(parents=True, exist_ok=True)
    images = output / "images"
    images.mkdir(parents=True, exist_ok=True)
    jsonl_path = output / "dagger.jsonl"
    gt = load_gt("val_unseen")
    env, turn_deg, step_m, max_steps = open_env(output, 100000, "val_unseen", rank=rank, world_size=world_size)
    ranked = [
        episode
        for episode in list(env.episodes)
        if episode.scene_id.split("/")[-2] not in HOLDOUT_SCENES
    ]
    if limit is not None:
        ranked = ranked[:limit]
    env.episodes = ranked
    env.total_episodes = len(ranked)
    env._current_episode_index = 0
    from ..rgbd_cwp import RGBDWaypointGenerator, forward_from_rotation

    generator = RGBDWaypointGenerator("cuda:0")
    worker = JevWorker(output / "jev_worker.log")
    worker.start()
    gate = _Beta(worker, beta, random.Random(seed + rank))
    bridge = BridgeModel(gate)
    agent = DecisionAgent(
        AdapterWaypointSource(),
        bridge,
        AgentConfig(memory_root=output / "memory", skills_root=_PACKAGE_ROOT / "skills", include_images=True),
    )
    written = 0
    try:
        while env.is_running:
            observation = env.reset()
            if not env.is_running or observation is None:
                break
            episode = env.get_current_episode()
            scene_id = episode.scene_id.split("/")[-2]
            episode_id = int(episode.episode_id)
            row = gt.get(str(episode_id))
            if row is None:
                continue
            locations = row["locations"]
            goal = tuple(float(value) for value in episode.goals[0].position)
            identity = f"{scene_id}_{episode_id}"
            labels: list[Any] = []
            sim = env._env.sim

            def before(position, forward, points, _sim=sim, _locations=locations, _goal=goal, _instruction=episode.instruction.instruction_text):
                converted = coerce_points(list(points))
                worlds = [
                    (point.index, body_to_world(position, forward, point.forward_m, point.left_m))
                    for point in converted
                ]
                label = label_pose(
                    locations=_locations,
                    agent=position,
                    goal=_goal,
                    worlds=worlds,
                    instruction=_instruction,
                    geodesic=lambda left, right, sim=_sim: _geodesic(sim, left, right),
                    include_clause=True,
                    stop_m=STOP_M,
                    off_path_m=OFF_PATH_M,
                )
                labels.append(label)
                allowed = {str(point.index) for point in converted} | {"stop"}
                gate.expert = _expert_response(label, allowed)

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
                image_dir=images,
                tag=identity,
                temperature_at=lambda _index: 0.0,
                snaps={},
                before_decision=before,
            )
            with jsonl_path.open("a", encoding="utf-8") as stream:
                for view, label in zip(result["views"], labels):
                    request = json.loads(json.dumps(view["request"]))
                    response = _expert_response(label, set(request["questions"]["waypoint"]["criteria"]))
                    if response is None:
                        continue
                    request["id"] = f"dagger_{identity}_{view['decision_index']}"
                    request["targets"] = {
                        "clause": {"label": label.clause},
                        "waypoint": {"label": response["answers"]["waypoint"]["decision"]},
                    }
                    stream.write(json.dumps(request, ensure_ascii=False) + "\n")
                    written += 1
            print(
                f"{identity} decisions={result['decisions']} success={result['success']} wrote={written}",
                flush=True,
            )
    finally:
        env.close()
        worker.close()
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="on-policy DAgger 采集或 1:1 混合")
    parser.add_argument("--output", default="")
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mix-dagger", default="")
    parser.add_argument("--mix-original", default="")
    parser.add_argument("--mix-output", default="")
    args = parser.parse_args(argv)
    if args.mix_dagger:
        count = mix_equal(Path(args.mix_dagger), Path(args.mix_original), Path(args.mix_output))
        print(f"mixed {count}", flush=True)
        return
    if not args.output:
        raise SystemExit("采集需要 --output")
    count = collect_onpolicy(
        output=Path(args.output),
        beta=args.beta,
        limit=args.limit,
        rank=args.rank,
        world_size=args.world_size,
        seed=args.seed,
    )
    print(f"wrote {count}", flush=True)


if __name__ == "__main__":
    main()
