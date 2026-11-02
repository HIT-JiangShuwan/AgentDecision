"""在 Habitat VLN-CE 上评测 CWP 可行性点 + Intern-Decision 选点。

仿真走 internnav 的 Habitat。Intern-Decision-4B 在另一个解释器里通过
scripts/jev_worker.py 打分，请求格式与进程内 DecisionEngine 相同。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .agent import AgentConfig, DecisionAgent
from .backends import AdapterWaypointSource, DecisionBackendError, DecisionModel
from .cwp_sft_agent import CwpSftAgent
from .schema import Observation
from .waypoint_exec import FORWARD, LEFT, STOP, forced_turn_actions, plan_waypoint_actions

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_R2R_CONFIG = _PACKAGE_ROOT / "configs" / "habitat" / "vln_r2r.yaml"
_RXR_CONFIG = _PACKAGE_ROOT / "configs" / "habitat" / "vln_rxr.yaml"
_VLN_CONFIG = _R2R_CONFIG
_R2R_EPISODES = (
    "/data/yinxin/VLN-CE/data/datasets/R2R_VLNCE_v1-3_preprocessed/{split}/{split}.json.gz"
)
_EPISODES = _R2R_EPISODES
_RXR_EPISODES = "/data/yinxin/VLN-CE/data/datasets/RxR_VLNCE_v0/{split}/{split}_guide.json.gz"
_RXR_GT = "/data/yinxin/VLN-CE/data/datasets/RxR_VLNCE_v0/{split}/{split}_guide_gt.json.gz"
_SCENES = "/data/yinxin/VLN-CE/data/scene_datasets"
_JEV_PYTHON = os.environ.get(
    "INTERN_DECISION_PYTHON",
    "/home/yinxin/miniconda3/envs/intern_decision_cudnn915/bin/python",
)
_WORKER = _PACKAGE_ROOT / "scripts" / "jev_worker.py"
_STUCK_M = 0.15
PANORAMA_SENSOR_HEIGHT_M = 1.25


class JevWorker(DecisionModel):
    """把选点请求交给 Intern-Decision 解释器，并保留上一次应答。"""

    def __init__(self, log_path: Path | None = None) -> None:
        super().__init__()
        self.log_path = log_path
        self.last_response: dict[str, Any] = {}
        self.speed: dict[str, Any] = {}
        self._proc: subprocess.Popen[str] | None = None
        self._responses: Any = None
        self._next_id = 0

    def start(self) -> None:
        read_fd, write_fd = os.pipe()
        if self.log_path is None:
            log = None
        else:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            log = self.log_path.open("w", encoding="utf-8")
        env = os.environ.copy()
        env["JEV_RESPONSE_FD"] = str(write_fd)
        env.setdefault("INTERN_DECISION_CHECKPOINT", "/data/yinxin/models/Intern-Decision-4B")
        env.setdefault("AGENT_DECISION_DEVICE", "cuda")
        env.setdefault("AGENT_DECISION_DTYPE", "bfloat16")
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        env["PYTHONUNBUFFERED"] = "1"
        self._proc = subprocess.Popen(
            [_JEV_PYTHON, str(_WORKER)],
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
            pass_fds=(write_fd,),
        )
        os.close(write_fd)
        self._responses = os.fdopen(read_fd, "r", buffering=1)
        ready = self._read_line(600.0)
        if not ready.get("ready"):
            raise DecisionBackendError(ready.get("error") or "Intern-Decision worker 未能启动")
        self.speed = dict(ready.get("speed") or {})

    def predict(self, request: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        if self._proc is None or self._proc.stdin is None:
            raise DecisionBackendError("Intern-Decision worker 尚未启动")
        self._next_id += 1
        ident = self._next_id
        self._proc.stdin.write(json.dumps({"id": ident, "request": request}) + "\n")
        self._proc.stdin.flush()
        payload = self._read_line(180.0)
        if payload.get("id") != ident:
            raise DecisionBackendError(f"Intern-Decision 应答序号不一致: {payload.get('id')}")
        if not payload.get("ok"):
            raise DecisionBackendError(str(payload.get("error") or "predict failed"))
        response = payload["response"]
        self.last_response = response
        return response

    def close(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.write(json.dumps({"cmd": "close"}) + "\n")
                proc.stdin.flush()
                proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        if self._responses is not None:
            self._responses.close()
        self._proc = None

    def _read_line(self, timeout: float) -> dict[str, Any]:
        if self._responses is None or self._proc is None:
            raise DecisionBackendError("Intern-Decision worker 没有应答通道")
        deadline = time.perf_counter() + timeout
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise DecisionBackendError("等待 Intern-Decision 超时")
            ready, _, _ = select.select([self._responses], [], [], remaining)
            if not ready:
                continue
            line = self._responses.readline()
            if line:
                return json.loads(line)
            code = self._proc.poll()
            tail = _tail(self.log_path) if self.log_path is not None else ""
            raise DecisionBackendError(f"Intern-Decision worker 退出 code={code} {tail}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="VLN-CE 上评测 Jev 选点")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--output", default=str(_PACKAGE_ROOT / "outputs" / "vlnce_val_unseen_500"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--dataset", choices=("r2r", "rxr"), default="r2r")
    parser.add_argument("--rxr-lang", default="en", help="RxR 语言: en/hi/te/all")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--id-file", default="")
    parser.add_argument(
        "--sft-harness",
        action="store_true",
        help="与 cwp-id 对齐：只问 waypoint、键是峰下标、JPEG；R2R/RxR 都走 1m 截断",
    )
    parser.add_argument("--merge", action="store_true", help="合并各 rank 的 progress，写出总 SR/SPL")
    parser.add_argument("--watch", action="store_true", help="轮询合并，直到收到 SIGTERM")
    parser.add_argument("--watch-interval", type=float, default=5.0)
    parser.add_argument(
        "--pano-only",
        action="store_true",
        help="Jev 只喂 360° ERP，不再喂前方 224x224",
    )
    args = parser.parse_args(argv)
    if args.merge:
        output = Path(args.output)
        if args.watch:
            _watch_merge(output, max(0.5, float(args.watch_interval)))
        else:
            _print_merged(merge_eval_output(output))
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if args.sft_harness or args.pano_only:
        os.environ["JEV_IMAGE_SHM"] = "0"
    if args.pano_only:
        os.environ["JEV_PANO"] = "replace"
    if args.checkpoint:
        os.environ["INTERN_DECISION_CHECKPOINT"] = args.checkpoint
    os.environ.setdefault("MAGNUM_LOG", "quiet")
    os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    worker = JevWorker()
    print(f"loading Intern-Decision via {_JEV_PYTHON}", flush=True)
    worker.start()
    print(f"Intern-Decision ready {worker.speed}", flush=True)
    env = None
    try:
        pano_mode = _pano_mode()
        env, turn_deg, step_m, max_steps = open_env(
            output,
            args.episodes,
            args.split,
            rank=args.rank,
            world_size=args.world_size,
            episode_keys=_load_episode_keys(args.id_file),
            dataset=args.dataset,
            rxr_lang=args.rxr_lang,
            panorama=bool(pano_mode),
        )
        from .rgbd_cwp import RGBDWaypointGenerator, forward_from_rotation

        print("loading RGB-D CWP", flush=True)
        generator = RGBDWaypointGenerator("cuda:0")
        print("RGB-D CWP ready", flush=True)
        if args.sft_harness:
            agent: Any = CwpSftAgent(worker)
            print(
                f"harness=cwp-sft jpeg 224x224 no-shm 1m-cap pano={pano_mode or 'off'} dataset={args.dataset}",
                flush=True,
            )
        else:
            agent = DecisionAgent(
                AdapterWaypointSource(),
                worker,
                AgentConfig(
                    memory_root=output / "memory",
                    skills_root=_PACKAGE_ROOT / "skills",
                    include_images=True,
                    persist_memory=False,
                    max_select_attempts=int(os.environ.get("AGENT_DECISION_SELECT_ATTEMPTS", "1")),
                ),
            )
            print(
                f"harness=decision jpeg 224x224 no-shm 1m-cap pano={pano_mode or 'off'} dataset={args.dataset}",
                flush=True,
            )
        run_eval(
            env=env,
            agent=agent,
            worker=worker,
            generator=generator,
            forward_from_rotation=forward_from_rotation,
            output=output,
            turn_deg=turn_deg,
            step_m=step_m,
            max_steps=max_steps,
            sft_harness=args.sft_harness,
            dataset=args.dataset,
            world_size=args.world_size,
        )
    finally:
        if env is not None:
            env.close()
        worker.close()


def open_env(
    output: Path,
    max_episodes: int,
    split: str,
    rank: int = 0,
    world_size: int = 1,
    episode_keys: list[tuple[str, int]] | None = None,
    dataset: str = "r2r",
    rxr_lang: str = "en",
    panorama: bool = False,
    max_episode_steps: int | None = None,
):
    import habitat
    from habitat.config.default_structured_configs import CollisionsMeasurementConfig, HabitatSimEquirectangularRGBSensorConfig
    from habitat_baselines.config.default import get_config as get_habitat_config

    import internnav.habitat_extensions.vln.measures  # noqa: F401
    from internnav.configs.evaluator import EnvCfg
    from internnav.env.habitat_env import HabitatEnv

    from . import rxr_dataset  # noqa: F401

    dataset = (dataset or "r2r").strip().lower()
    lang = (rxr_lang or "en").strip().lower()
    config_path = _RXR_CONFIG if dataset == "rxr" else _R2R_CONFIG
    episodes = _RXR_EPISODES if dataset == "rxr" else _R2R_EPISODES
    if dataset == "rxr":
        os.environ["RXR_LANG"] = lang
        os.environ["RXR_GT_PATH"] = _RXR_GT.format(split=split)
    config = get_habitat_config(str(config_path))
    with habitat.config.read_write(config):
        config.habitat.seed = 0
        config.habitat.dataset.split = split
        config.habitat.dataset.data_path = episodes
        config.habitat.dataset.scenes_dir = _SCENES
        config.habitat.dataset.content_scenes = ["*"]
        config.habitat.simulator.habitat_sim_v0.gpu_device_id = 0
        if max_episode_steps is not None:
            config.habitat.environment.max_episode_steps = int(max_episode_steps)
        config.habitat.task.measurements.update({"collisions": CollisionsMeasurementConfig()})
        if os.environ.get("CWP_BATCH_RENDER", "0") == "1":
            _add_view_sensors(config)
        if panorama:
            from omegaconf import OmegaConf

            sensor = OmegaConf.to_container(OmegaConf.structured(
                HabitatSimEquirectangularRGBSensorConfig(
                    width=1280, height=640, position=[0.0, PANORAMA_SENSOR_HEIGHT_M, 0.0]
                )
            ), resolve=True)
            sensor["uuid"] = "panorama"
            config.habitat.simulator.agents.main_agent.sim_sensors["panorama"] = sensor
    turn_deg = float(config.habitat.simulator.turn_angle)
    step_m = float(config.habitat.simulator.forward_step_size)
    max_steps = int(config.habitat.environment.max_episode_steps)
    env = HabitatEnv(
        EnvCfg(
            env_type="habitat",
            env_settings={
                "habitat_config": config,
                "output_path": str(output),
                "max_episodes": max_episodes,
                "rank": rank,
                "world_size": world_size,
            },
        )
    )
    if not hasattr(env, "total_episodes"):
        env.total_episodes = len(env.episodes)
    if episode_keys:
        _filter_episode_keys(env, episode_keys)
    print(
        f"dataset={dataset} split={split} lang={lang if dataset == 'rxr' else '-'} "
        f"episodes={env.total_episodes} pending={len(env.episodes)} "
        f"max_steps={max_steps} turn={turn_deg} step={step_m}",
        flush=True,
    )
    return env, turn_deg, step_m, max_steps


def _load_episode_keys(path: str) -> list[tuple[str, int]] | None:
    if not path:
        return None
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return [(str(row["scene_id"]), int(row["episode_id"])) for row in rows]


def _filter_episode_keys(env: Any, keys: list[tuple[str, int]]) -> None:
    by: dict[tuple[str, int], Any] = {}
    for episode in list(env.episodes):
        scene = episode.scene_id.split("/")[-2]
        by[(scene, int(episode.episode_id))] = episode
    missing = [key for key in keys if key not in by]
    if missing:
        raise RuntimeError(f"数据集里没有这些 episode: {missing[:5]}")
    env.episodes = [by[key] for key in keys]
    env.total_episodes = len(env.episodes)
    env._current_episode_index = 0


def _add_view_sensors(config: Any) -> None:
    """给智能体加 12 组朝向差 30° 的 RGB/深度，一次渲染拿完全部视图。"""

    from omegaconf import OmegaConf

    sensors = config.habitat.simulator.agents.main_agent.sim_sensors
    rgb = OmegaConf.to_container(sensors.rgb_sensor, resolve=True)
    depth = OmegaConf.to_container(sensors.depth_sensor, resolve=True)
    for index in range(12):
        yaw = -math.radians(30.0 * index)
        sensors[f"cwp_rgb_{index}"] = _oriented(rgb, f"cwp_rgb_{index}", yaw)
        sensors[f"cwp_depth_{index}"] = _oriented(depth, f"cwp_depth_{index}", yaw)


def _oriented(template: dict[str, Any], uuid: str, yaw: float) -> dict[str, Any]:
    sensor = dict(template)
    sensor["uuid"] = uuid
    sensor["orientation"] = [0.0, float(yaw), 0.0]
    return sensor


def run_eval(
    *,
    env: Any,
    agent: Any,
    worker: JevWorker,
    generator: Any,
    forward_from_rotation: Any,
    output: Path,
    turn_deg: float,
    step_m: float,
    max_steps: int,
    sft_harness: bool = False,
    dataset: str = "r2r",
    world_size: int = 1,
) -> None:
    from .frame_shm import FrameBuffer
    from .jev_speed import decision_jpeg_path

    progress_path = output / "progress.json"
    latency_path = output / "latency.jsonl"
    pano_mode = _pano_mode()
    if pano_mode:
        os.environ["JEV_IMAGE_SHM"] = "0"
    rgb_path = decision_jpeg_path(output)
    pano_path = decision_jpeg_path(output, kind="pano") if pano_mode else None
    use_shm = (not sft_harness) and os.environ.get("JEV_IMAGE_SHM", "1") != "0" and not pano_mode
    frames = FrameBuffer() if use_shm else None
    try:
        _run_episodes(
            env=env,
            agent=agent,
            worker=worker,
            generator=generator,
            forward_from_rotation=forward_from_rotation,
            output=output,
            turn_deg=turn_deg,
            step_m=step_m,
            max_steps=max_steps,
            sft_harness=sft_harness,
            progress_path=progress_path,
            latency_path=latency_path,
            rgb_path=rgb_path,
            frames=frames,
            dataset=dataset,
            world_size=world_size,
            pano_mode=pano_mode,
            pano_path=pano_path,
        )
    finally:
        if frames is not None:
            frames.close()
        if rgb_path.resolve().parent != output.resolve():
            rgb_path.unlink(missing_ok=True)
        if pano_path is not None and pano_path.resolve().parent != output.resolve():
            pano_path.unlink(missing_ok=True)


def _run_episodes(
    *,
    env: Any,
    agent: Any,
    worker: JevWorker,
    generator: Any,
    forward_from_rotation: Any,
    output: Path,
    turn_deg: float,
    step_m: float,
    max_steps: int,
    sft_harness: bool = False,
    progress_path: Path,
    latency_path: Path,
    rgb_path: Path,
    frames: Any,
    dataset: str = "r2r",
    world_size: int = 1,
    pano_mode: str = "",
    pano_path: Path | None = None,
) -> None:
    checked_jpeg = False
    checked_pano = False
    while env.is_running:
        observation = env.reset()
        if not env.is_running or observation is None:
            break
        episode = env.get_current_episode()
        scene_id = episode.scene_id.split("/")[-2]
        episode_id = int(episode.episode_id)
        instruction = episode.instruction.instruction_text
        identity = f"{scene_id}_{episode_id}"
        agent.reset(identity, instruction)
        done = False
        called_stop = False
        steps = 0
        decisions = 0
        trace = [_agent_xyz(env)]
        while not done and steps < max_steps:
            if (not sft_harness) and agent.memory is not None and agent.memory.failure_streak >= 3:
                done, steps, moved, collided, _forwarded = _apply_actions(
                    env, forced_turn_actions(turn_deg), steps, max_steps
                )
                agent.note_forced_turn(moved, collided)
                trace.append(_agent_xyz(env))
                if done or steps >= max_steps:
                    break
            sim = env._env.sim
            wall_started = time.perf_counter()
            points, front, timings = generator.predict(sim)
            frame = _uint8_rgb(front)
            if tuple(frame.shape[:2]) != (224, 224):
                raise RuntimeError(f"CWP 前视必须是 224x224，实际 {tuple(frame.shape[:2])}")
            image_shm = None if sft_harness or pano_mode else (frames.write(frame) if frames is not None else None)
            if pano_mode:
                if pano_path is None:
                    raise RuntimeError("JEV_PANO=replace 已开但缺少 pano JPEG 路径")
                Image.fromarray(_read_panorama(sim)).save(pano_path, format="JPEG", quality=90)
                if not checked_pano:
                    with Image.open(pano_path) as saved:
                        if saved.size != (1280, 640):
                            raise RuntimeError(f"pano JPEG 必须是 1280x640，实际 {saved.size}")
                    print(
                        f"jev_pano 1280x640 jpeg PanoVLN-ERP replace dataset={dataset} path={pano_path}",
                        flush=True,
                    )
                    checked_pano = True
                decision_rgb = str(pano_path)
            elif image_shm is None:
                Image.fromarray(frame).save(rgb_path, format="JPEG", quality=90)
                if not checked_jpeg:
                    with Image.open(rgb_path) as saved:
                        if saved.size != (224, 224):
                            raise RuntimeError(f"JPEG 必须是 224x224，实际 {saved.size}")
                    print(
                        f"jev_image 224x224 jpeg no-shm dataset={dataset} path={rgb_path}",
                        flush=True,
                    )
                    checked_jpeg = True
                decision_rgb = str(rgb_path)
            else:
                decision_rgb = None
            state = sim.get_agent_state()
            position = tuple(float(value) for value in state.position)
            forward = tuple(float(value) for value in forward_from_rotation(state.rotation))
            if not points:
                worker.last_response = {}
                latency = _latency_row(
                    scene_id,
                    episode_id,
                    decisions,
                    timings,
                    wall_started,
                    worker,
                    stop=False,
                    index=None,
                    fallback=False,
                    empty=True,
                )
                _append(latency_path, latency)
                done, steps, _moved, _collided, _forwarded = _apply_actions(
                    env, [LEFT, LEFT], steps, max_steps
                )
                trace.append(_agent_xyz(env))
                continue
            decision = agent.step(
                Observation(
                    episode_id=identity,
                    instruction=instruction,
                    step_id=decisions,
                    rgb_path=decision_rgb,
                    image_shm=image_shm,
                    position=position,
                    forward=forward,
                    points=points,
                    scene_id=scene_id,
                )
            )
            decisions += 1
            latency = _latency_row(
                scene_id,
                episode_id,
                decisions,
                timings,
                wall_started,
                worker,
                stop=decision.stop,
                index=decision.index,
                fallback=decision.fallback,
                empty=False,
            )
            _append(latency_path, latency)
            if decision.hold:
                continue
            if decision.stop:
                called_stop = True
                done, steps, _moved, _collided, _forwarded = _apply_actions(env, [STOP], steps, max_steps)
                trace.append(_agent_xyz(env))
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
            trace.append(_agent_xyz(env))
            if sft_harness:
                continue
            if not done and (collided or (forwarded and moved < _STUCK_M)):
                angle = None if decision.angle_ccw_rad is None else math.degrees(decision.angle_ccw_rad) % 360.0
                reason = "collision" if collided else "no_progress"
                agent.record_failure(decision.index, reason, angle)
            elif forwarded:
                agent.note_progress(moved)
        metrics = env.get_metrics()
        success = float(metrics["success"])
        topdown = ""
        if success < 1.0:
            topdown = f"failures/{identity}.jpg"
            try:
                _save_failure_topdown(output / topdown, env._env.sim, episode, trace)
            except Exception as exc:
                topdown = ""
                print(f"topdown {identity} failed: {type(exc).__name__}: {exc}", flush=True)
        record = {
            "scene_id": scene_id,
            "episode_id": episode_id,
            "success": success,
            "spl": float(metrics["spl"]),
            "ne": float(metrics["distance_to_goal"]),
            "os": metrics.get("oracle_success"),
            "ndtw": metrics.get("ndtw"),
            "steps": steps,
            "decisions": decisions,
            "step_limit": steps >= max_steps and not called_stop,
            "topdown": topdown,
            "rejected_stops": 0 if sft_harness else _rejected_stops(agent),
        }
        _append(progress_path, record)
        _write_result(output)
        done_count = _progress_rows(progress_path)
        summary = json.loads((output / "result.json").read_text(encoding="utf-8"))
        if world_size > 1:
            print(
                f"[{len(done_count)}/{env.total_episodes}] {identity} "
                f"success={int(success)} spl={float(metrics['spl']):.3f} "
                f"ne={float(metrics['distance_to_goal']):.3f} "
                f"steps={steps} decisions={decisions}",
                flush=True,
            )
        else:
            print(
                f"[{len(done_count)}/{env.total_episodes}] {identity} "
                f"SR={summary['SR']:.3f} SPL={summary['SPL']:.3f} NE={summary['NE']:.3f} "
                f"steps={steps} decisions={decisions} "
                f"wall_s={summary['latency_seconds']['mean']:.3f}",
                flush=True,
            )
    _write_result(output)


def _rejected_stops(agent: Any) -> int:
    memory = getattr(agent, "memory", None)
    if memory is None:
        return 0
    return sum(1 for row in memory.durable.get("failures") or [] if row.get("reason") == "rejected-stop")


def _agent_xyz(env: Any) -> list[float]:
    position = env._env.sim.get_agent_state().position
    return [round(float(position[0]), 3), round(float(position[1]), 3), round(float(position[2]), 3)]


def _save_failure_topdown(path: Path, sim: Any, episode: Any, trace: list[list[float]]) -> None:
    """蓝线是智能体，橙线是参考路径，红圈是目标。"""

    from habitat.utils.visualizations import maps
    from PIL import ImageDraw

    path.parent.mkdir(parents=True, exist_ok=True)
    grid = maps.get_topdown_map_from_sim(sim, map_resolution=1024, draw_border=True)
    image = Image.fromarray(maps.colorize_topdown_map(grid))
    draw = ImageDraw.Draw(image)

    def project(points: list[Any]) -> list[tuple[int, int]]:
        coords = []
        for point in points:
            if point is None or len(point) < 3:
                continue
            row, col = maps.to_grid(float(point[2]), float(point[0]), grid.shape[:2], sim=sim)
            coords.append((int(col), int(row)))
        return coords

    def stroke(coords: list[tuple[int, int]], color: tuple[int, int, int], width: int) -> None:
        if len(coords) >= 2:
            draw.line(coords, fill=color, width=width)
        if not coords:
            return
        for point, outline in ((coords[0], False), (coords[-1], True)):
            x, y = point
            box = (x - 5, y - 5, x + 5, y + 5)
            if outline:
                draw.ellipse(box, outline=color, width=2)
            else:
                draw.ellipse(box, fill=color)

    reference = [list(point) for point in (getattr(episode, "reference_path", None) or [])]
    goals = []
    for goal in getattr(episode, "goals", None) or []:
        position = getattr(goal, "position", None)
        if position is not None:
            goals.append([float(value) for value in position])
    stroke(project(reference), (255, 140, 0), 2)
    stroke(project(trace), (31, 78, 121), 3)
    for x, y in project(goals):
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=(220, 40, 40), width=2)
    draw.rectangle((8, 8, 520, 36), fill=(255, 255, 255))
    draw.text((16, 14), "blue: agent   orange: reference   red: goal", fill=(0, 0, 0))
    image.save(path, quality=90)


def _apply_actions(
    env: Any,
    actions: list[int],
    steps: int,
    max_steps: int,
    on_observation: Any = None,
) -> tuple[bool, int, float, bool, bool]:
    sim = env._env.sim
    start = np.asarray(sim.get_agent_state().position, dtype=np.float64)
    done = False
    collided = False
    forwarded = False
    for action in actions:
        if steps >= max_steps:
            break
        _obs, _reward, done, _info = env.step(int(action))
        if on_observation is not None:
            on_observation(_obs)
        steps += 1
        if int(action) == FORWARD:
            forwarded = True
        if bool(sim.previous_step_collided):
            collided = True
            if int(action) == FORWARD:
                break
        if done:
            break
    end = np.asarray(sim.get_agent_state().position, dtype=np.float64)
    moved = float(math.hypot(end[0] - start[0], end[2] - start[2]))
    return done, steps, moved, collided, forwarded


def _latency_row(
    scene_id: str,
    episode_id: int,
    decision_index: int,
    timings: dict[str, float],
    wall_started: float,
    worker: JevWorker,
    *,
    stop: bool,
    index: int | None,
    fallback: bool,
    empty: bool,
) -> dict[str, Any]:
    response = worker.last_response or {}
    timing = response.get("timing") or {}
    usage = response.get("usage") or {}
    return {
        "scene_id": scene_id,
        "episode_id": episode_id,
        "decision_index": decision_index,
        "capture_seconds": timings["capture_seconds"],
        "cwp_seconds": timings["cwp_seconds"],
        "jev_inference_ms": float(timing.get("inference_ms") or 0.0),
        "jev_encode_ms": float(timing.get("encode_ms") or 0.0),
        "jev_input_tokens": int(usage.get("input_tokens") or 0),
        "wall_seconds": time.perf_counter() - wall_started,
        "stop": stop,
        "index": index,
        "fallback": fallback,
        "empty_points": empty,
    }


def _pano_mode() -> str:
    raw = (os.environ.get("JEV_PANO") or "").strip().lower()
    if raw in {"replace", "only", "pano"}:
        return "replace"
    return ""


def _read_panorama(sim: Any) -> np.ndarray:
    observations = sim.get_sensor_observations()
    suite = getattr(sim, "_sensor_suite", None)
    if suite is not None:
        observations = suite.get_observations(observations)
    if observations is None or "panorama" not in observations:
        raise RuntimeError("JEV_PANO 需要 Habitat EquirectangularRGB panorama 传感器")
    array = np.asarray(observations["panorama"])[..., :3]
    if tuple(array.shape[:2]) != (640, 1280):
        raise RuntimeError(f"panorama 必须是 640x1280，实际 {tuple(array.shape[:2])}")
    return _uint8_rgb(array)


def _uint8_rgb(front: np.ndarray) -> np.ndarray:
    array = np.asarray(front)
    if array.dtype != np.uint8:
        if float(array.max()) <= 1.5:
            array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    return array


def _append(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _progress_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "scene_id" in row:
            rows.append(row)
    return rows


def merge_eval_output(output: Path) -> dict[str, Any]:
    """把 rank*/progress.json 合成一份，按全体 episode 重算 SR/SPL/NE。"""

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rank_dirs = sorted(path for path in output.glob("rank*") if path.is_dir())
    sources = rank_dirs if rank_dirs else [output]
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for source in sources:
        for row in _progress_rows(source / "progress.json"):
            key = (str(row.get("scene_id")), str(row.get("episode_id")))
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
    if rank_dirs:
        progress_path = output / "progress.json"
        progress_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        latencies: list[str] = []
        for source in sources:
            latency_path = source / "latency.jsonl"
            if not latency_path.is_file():
                continue
            for line in latency_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    latencies.append(line)
        (output / "latency.jsonl").write_text(
            ("\n".join(latencies) + "\n") if latencies else "",
            encoding="utf-8",
        )
    _write_result(output)
    return json.loads((output / "result.json").read_text(encoding="utf-8"))


def _print_merged(result: dict[str, Any]) -> None:
    extra = ""
    if "OS" in result:
        extra += f" OS={result['OS']:.3f}"
    if "nDTW" in result:
        extra += f" nDTW={result['nDTW']:.3f}"
    if "SDTW" in result:
        extra += f" SDTW={result['SDTW']:.3f}"
    print(
        f"[all {result['episodes']}] "
        f"SR={result['SR']:.3f} SPL={result['SPL']:.3f} NE={result['NE']:.3f}{extra}",
        flush=True,
    )


def _watch_merge(output: Path, interval: float) -> None:
    stop = False

    def _stop(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    last: tuple[int, float, float, float] | None = None
    while not stop:
        try:
            result = merge_eval_output(output)
        except (OSError, ValueError, json.JSONDecodeError):
            time.sleep(interval)
            continue
        key = (
            int(result["episodes"]),
            round(float(result["SR"]), 6),
            round(float(result["SPL"]), 6),
            round(float(result["NE"]), 6),
        )
        if key != last:
            _print_merged(result)
            last = key
        slept = 0.0
        while not stop and slept < interval:
            time.sleep(min(0.5, interval - slept))
            slept += 0.5
    try:
        _print_merged(merge_eval_output(output))
    except (OSError, ValueError, json.JSONDecodeError):
        pass


def _write_result(output: Path) -> None:
    rows = _progress_rows(output / "progress.json")
    latencies = []
    latency_path = output / "latency.jsonl"
    if latency_path.is_file():
        latencies = [json.loads(line) for line in latency_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    finite_ne = [float(row["ne"]) for row in rows if math.isfinite(float(row["ne"]))]
    result = {
        "episodes": len(rows),
        "SR": _mean([float(row["success"]) for row in rows]),
        "SPL": _mean([float(row["spl"]) for row in rows]),
        "NE": _mean(finite_ne),
        "latency_seconds": _stats([float(row["wall_seconds"]) for row in latencies]),
        "capture_seconds": _stats([float(row["capture_seconds"]) for row in latencies]),
        "cwp_seconds": _stats([float(row["cwp_seconds"]) for row in latencies]),
        "jev_inference_ms": _stats([float(row["jev_inference_ms"]) for row in latencies]),
        "jev_encode_ms": _stats([float(row.get("jev_encode_ms") or 0.0) for row in latencies]),
        "jev_input_tokens": _stats([float(row.get("jev_input_tokens") or 0.0) for row in latencies]),
    }
    os_values = [float(row["os"]) for row in rows if row.get("os") is not None]
    ndtw_values = [float(row["ndtw"]) for row in rows if row.get("ndtw") is not None]
    if os_values:
        result["OS"] = _mean(os_values)
    if ndtw_values:
        result["nDTW"] = _mean(ndtw_values)
        result["SDTW"] = _mean(
            [
                float(row["success"]) * float(row["ndtw"])
                for row in rows
                if row.get("ndtw") is not None
            ]
        )
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p90": 0.0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p90": float(np.percentile(array, 90)),
    }


def _tail(path: Path, limit: int = 800) -> str:
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    return text[-limit:]


if __name__ == "__main__":
    main()
