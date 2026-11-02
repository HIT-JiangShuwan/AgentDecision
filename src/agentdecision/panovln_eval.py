"""R2R-CE evaluation of PanoVLN direct CWP candidate selection."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import habitat_eval as harness
from .cwp_sft_agent import CwpSftAgent
from .panovln_adapter import VisualChoiceModel, annotate_panorama
from .schema import Observation
from .waypoint_exec import LEFT, STOP, plan_waypoint_actions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", default="/data/yinxin/models/PanoVLN")
    parser.add_argument("--python", default="/data/yinxin/envs/panovln/bin/python")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--id-file", default="")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Optional shorter step limit for smoke tests")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in (
        "config.json", "progress.json", "decisions.jsonl", "latency.jsonl", "panovln_worker.log"
    )):
        raise RuntimeError("Output already contains evaluation files; use a fresh directory")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["PANOVLN_CHECKPOINT"] = args.checkpoint
    os.environ.setdefault("CWP_BATCH_RENDER", "1")
    harness._JEV_PYTHON = args.python
    harness._WORKER = harness._PACKAGE_ROOT / "scripts" / "panovln_worker.py"
    (output / "config.json").write_text(json.dumps({
        "policy": "panovln_agentdecision_visual_choice", "checkpoint": args.checkpoint,
        "split": args.split, "episodes": args.episodes,
        "history": "panovln_atomic_step_rgb_last_100_max_10_memory_plus_current",
        "image": "numbered_cwp_equirectangular_panorama",
        "choice_scoring": "native_generate_direct_waypoint_id", "max_waypoint_distance_m": 1.0,
        "smoke_max_steps_override": args.max_steps,
    }, indent=2) + "\n", encoding="utf-8")
    worker = harness.JevWorker(output / "panovln_worker.log")
    env = None
    try:
        worker.start()
        env, turn_deg, step_m, max_steps = harness.open_env(
            output, 100000 if args.id_file else args.episodes, args.split,
            episode_keys=harness._load_episode_keys(args.id_file), panorama=True,
        )
        if args.max_steps is not None:
            max_steps = min(max_steps, args.max_steps)
        if args.id_file:
            env.episodes = env.episodes[:args.episodes]
            env.total_episodes = len(env.episodes)
        from .rgbd_cwp import RGBDWaypointGenerator, forward_from_rotation

        generator = RGBDWaypointGenerator("cuda:0")
        run(env, worker, generator, forward_from_rotation, output, turn_deg, step_m, max_steps)
    finally:
        if env is not None:
            env.close()
        worker.close()


def run(env, worker, generator, forward_from_rotation, output, turn_deg, step_m, max_steps):
    image_path = output / "current_panorama.png"
    visual_model = VisualChoiceModel(worker)
    agent = CwpSftAgent(visual_model)
    history_dir = tempfile.TemporaryDirectory(prefix="panovln-frames-", dir=output)
    history_paths = []
    frame_number = 0

    def record_frame(observation):
        nonlocal frame_number
        panorama = np.asarray(observation["panorama"])[..., :3]
        if panorama.shape != (640, 1280, 3):
            raise RuntimeError(f"Unexpected panorama shape: {panorama.shape}")
        path = Path(history_dir.name) / f"{frame_number:06d}.png"
        frame_number += 1
        Image.fromarray(harness._uint8_rgb(panorama)).save(path)
        history_paths.append(str(path))
        if len(history_paths) > 100:
            Path(history_paths.pop(0)).unlink()

    try:
        while env.is_running:
            observation = env.reset()
            if not env.is_running or observation is None:
                break
            episode = env.get_current_episode()
            scene_id = episode.scene_id.split("/")[-2]
            episode_id = int(episode.episode_id)
            identity = f"{scene_id}_{episode_id}"
            instruction = episode.instruction.instruction_text
            agent.reset(identity, instruction)
            for path in history_paths:
                Path(path).unlink()
            history_paths.clear()
            record_frame(observation)
            steps = decisions = 0
            done = called_stop = False
            trace = [harness._agent_xyz(env)]
            while not done and steps < max_steps:
                started = time.perf_counter()
                sim = env._env.sim
                points, _front, timings = generator.predict(sim)
                if not points:
                    done, steps, _, _, _ = harness._apply_actions(
                        env, [LEFT, LEFT], steps, max_steps, on_observation=record_frame)
                    trace.append(harness._agent_xyz(env))
                    harness._append(output / "decisions.jsonl", {
                        "scene_id": scene_id, "episode_id": episode_id, "step": steps,
                        "empty_points": True,
                    })
                    continue
                with Image.open(history_paths[-1]) as panorama:
                    image, markers = annotate_panorama(
                        panorama, points, sensor_height=harness.PANORAMA_SENSOR_HEIGHT_M,
                        bottom_crop_degrees=float(worker.speed["erp_bottom_crop_degrees"]),
                    )
                image.save(image_path)
                visual_model.rgb_history = history_paths
                if decisions == 0:
                    examples = output / "annotated_examples"
                    examples.mkdir(exist_ok=True)
                    image.save(examples / f"{identity}.png")
                state = sim.get_agent_state()
                position = tuple(float(value) for value in state.position)
                forward = tuple(float(value) for value in forward_from_rotation(state.rotation))
                worker.last_response = {}
                decision = agent.step(Observation(
                    episode_id=identity, instruction=instruction, step_id=decisions,
                    rgb_path=str(image_path), position=position, forward=forward,
                    points=points, scene_id=scene_id,
                ))
                if decision.fallback:
                    harness._append(output / "decisions.jsonl", {
                        "scene_id": scene_id, "episode_id": episode_id, "step": steps,
                        "request": agent.last_request, "model_request": visual_model.last_request,
                        "visual_to_cwp_index": visual_model.last_translation,
                        "prediction": worker.last_response, "markers": markers, "invalid_choice": True,
                    })
                    raise RuntimeError("Invalid PanoVLN choice: raw output saved; refusing CWP-score fallback")
                decisions += 1
                if decision.stop:
                    executable = [STOP]
                    called_stop = True
                else:
                    executable = plan_waypoint_actions(
                        forward, position, decision.world or position, float(decision.distance_m or step_m),
                        turn_deg=turn_deg, step_m=step_m, max_distance_m=1.0,
                    )
                harness._append(output / "decisions.jsonl", {
                    "scene_id": scene_id, "episode_id": episode_id, "step": steps,
                    "request": agent.last_request, "prediction": worker.last_response,
                    "model_request": visual_model.last_request,
                    "visual_to_cwp_index": visual_model.last_translation,
                    "markers": markers, "mapping": agent.last_mapping,
                    "candidates": [list(point) for point in points],
                    "selected_id": "stop" if decision.stop else str(decision.index),
                    "selected_visual_id": "STOP" if decision.stop else str(decision.index + 1),
                    "planned_actions": executable,
                })
                latency = harness._latency_row(scene_id, episode_id, decisions, timings, started, worker,
                                               stop=called_stop, index=decision.index,
                                               fallback=False, empty=False)
                harness._append(output / "latency.jsonl", latency)
                done, steps, _, _, _ = harness._apply_actions(
                    env, executable, steps, max_steps, on_observation=record_frame)
                trace.append(harness._agent_xyz(env))
            metrics = env.get_metrics()
            harness._append(output / "progress.json", {
                "scene_id": scene_id, "episode_id": episode_id, "success": float(metrics["success"]),
                "spl": float(metrics["spl"]), "ne": float(metrics["distance_to_goal"]),
                "os": metrics.get("oracle_success"), "ndtw": metrics.get("ndtw"),
                "steps": steps, "decisions": decisions, "step_limit": steps >= max_steps and not called_stop,
            })
            harness._write_result(output)
            print(f"{identity} {json.loads((output / 'result.json').read_text())}", flush=True)
    finally:
        image_path.unlink(missing_ok=True)
        history_dir.cleanup()


if __name__ == "__main__":
    main()
