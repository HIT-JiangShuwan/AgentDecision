"""FoV-90 RGB-D 可行性点。十二个视图只用于渲染，不把智能体留在新朝向上。"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

NUM_VIEWS = 12
CWP_ROOT = Path("/data/yinxin/temp/Discrete-Continuous-VLN")
DEMO_ROOT = Path("/data/yinxin/temp/feasibility_demo")
CKPT = CWP_ROOT / "waypoint_prediction/checkpoints/check_val_best_avg_wayscore_rgbd_fov90"
DEPTH_CKPT = CWP_ROOT / "data/pretrained_models/ddppo-models/gibson-2plus-resnet50.pth"
RESNET50 = Path("/home/yinxin/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth")


class RGBEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import resnet50

        backbone = resnet50(weights=None)
        backbone.load_state_dict(torch.load(RESNET50, map_location="cpu"))
        self.cnn = nn.Sequential(*list(backbone.children())[:-2])
        for param in self.parameters():
            param.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.eval()

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        image = rgb
        if image.dtype == torch.uint8:
            image = image.float().div(255.0)
        else:
            image = image.float()
            if float(image.detach().max()) > 1.5:
                image = image.div(255.0)
        image = image.permute(0, 3, 1, 2).contiguous()
        return self.cnn((image - self.mean) / self.std)


class RGBDWaypointGenerator:
    def __init__(self, device: str = "cuda:0") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        demo = str(DEMO_ROOT)
        cwp_pkg = str(CWP_ROOT / "waypoint_prediction")
        for path in (demo, cwp_pkg):
            if path not in sys.path:
                sys.path.insert(0, path)
        import run_preview as preview
        from rgbd_predictor import load_rgbd_predictor

        self.preview = preview
        self.predictor, _rgb_keys = load_rgbd_predictor(CKPT, self.device)
        self.depth_encoder = preview.load_depth_encoder(DEPTH_CKPT, self.device)
        self.rgb_encoder = RGBEncoder().to(self.device)
        self.rgb_encoder.eval()

    def predict(self, sim: Any) -> tuple[list[tuple[float, float, float]], np.ndarray, dict[str, float]]:
        state = sim.get_agent_state()
        position = np.asarray(state.position, dtype=np.float64)
        forward = forward_from_rotation(state.rotation)
        started = time.perf_counter()
        rgbs, depths = self._capture(sim, position, forward, state)
        capture_s = time.perf_counter() - started
        rgb_batch = _rgb_batch(rgbs).to(self.device)
        depth_batch = self.preview._depth_batch(depths).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        logits = self._logits(rgb_batch, depth_batch)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        cwp_s = time.perf_counter() - started
        points, _probs = self.preview.cwp_candidates(logits)
        front = np.asarray(rgbs[0])[..., :3]
        return points, front, {"capture_seconds": capture_s, "cwp_seconds": cwp_s}

    def _logits(self, rgb_batch: torch.Tensor, depth_batch: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return self.predictor(
                self.rgb_encoder(rgb_batch),
                self.depth_encoder({"depth": depth_batch}),
            ).float()

    def _capture(
        self,
        sim: Any,
        position: np.ndarray,
        forward: np.ndarray,
        state: Any,
    ) -> tuple[list[Any], list[Any]]:
        if os.environ.get("CWP_BATCH_RENDER", "0") == "1":
            return self._capture_batch(sim)

        rgbs: list[Any] = []
        depths: list[Any] = []
        try:
            for view_index in range(NUM_VIEWS):
                heading = _rotate_cw(forward, 30.0 * view_index)
                observations = sim.get_observations_at(
                    position.tolist(),
                    rotation_from_forward(heading),
                    keep_agent_at_new_pose=False,
                )
                if observations is None:
                    raise RuntimeError("十二视图渲染失败")
                rgb = np.asarray(_sensor(observations, "rgb"))
                depth = np.asarray(_sensor(observations, "depth"))
                _expect_shape(rgb, (224, 224), "CWP RGB")
                _expect_shape(depth, (256, 256), "CWP 深度")
                rgbs.append(rgb)
                depths.append(depth)
        finally:
            sim.set_agent_state(state.position, state.rotation)
        return rgbs, depths

    def _capture_batch(self, sim: Any) -> tuple[list[Any], list[Any]]:
        observations = sim.get_sensor_observations()
        suite = getattr(sim, "_sensor_suite", None)
        if suite is not None:
            observations = suite.get_observations(observations)
        if observations is None or "cwp_rgb_0" not in observations:
            raise RuntimeError("CWP_BATCH_RENDER=1 但模拟器没有 cwp_rgb_* 传感器")
        rgbs: list[Any] = []
        depths: list[Any] = []
        for view_index in range(NUM_VIEWS):
            rgb = np.asarray(_sensor(observations, f"cwp_rgb_{view_index}"))
            depth = np.asarray(_sensor(observations, f"cwp_depth_{view_index}"))
            _expect_shape(rgb, (224, 224), "CWP RGB")
            _expect_shape(depth, (256, 256), "CWP 深度")
            rgbs.append(rgb)
            depths.append(depth)
        return rgbs, depths


def rotation_from_forward(forward: np.ndarray) -> Any:
    """水平朝向 -> Habitat 四元数。agent 前向是相机 -Z。"""

    import quaternion

    vector = np.asarray(forward, dtype=np.float64).copy()
    vector[1] = 0.0
    norm = float(np.linalg.norm(vector))
    if norm < 1e-6:
        vector = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    else:
        vector = vector / norm
    axis_z = -vector
    axis_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    axis_x = np.cross(axis_y, axis_z)
    axis_x = axis_x / float(np.linalg.norm(axis_x))
    axis_y = np.cross(axis_z, axis_x)
    matrix = np.stack([axis_x, axis_y, axis_z], axis=1)
    return quaternion.from_rotation_matrix(matrix)


def forward_from_rotation(rotation: Any) -> np.ndarray:
    import quaternion

    matrix = quaternion.as_rotation_matrix(rotation)
    forward = -np.asarray(matrix[:, 2], dtype=np.float64)
    forward[1] = 0.0
    norm = float(np.linalg.norm(forward))
    if norm < 1e-6:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return forward / norm


def _rotate_cw(forward: np.ndarray, degrees: float) -> np.ndarray:
    theta = math.radians(degrees)
    cosine, sine = math.cos(theta), math.sin(theta)
    fx, fz = float(forward[0]), float(forward[2])
    return np.array([fx * cosine - fz * sine, 0.0, fx * sine + fz * cosine], dtype=np.float64)


def _sensor(observations: dict[str, Any], kind: str) -> Any:
    if kind not in observations:
        raise KeyError(f"观测里没有 {kind}: {list(observations)}")
    return observations[kind]


def _expect_shape(image: np.ndarray, size: tuple[int, int], name: str) -> None:
    if tuple(image.shape[:2]) != size:
        raise RuntimeError(f"{name} 分辨率是 {tuple(image.shape[:2])}，应为 {size}")


def _rgb_batch(rgbs: list[np.ndarray]) -> torch.Tensor:
    arrays = [np.asarray(image)[..., :3] for image in rgbs]
    return torch.from_numpy(np.stack(arrays, axis=0))
