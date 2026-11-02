"""可行性点来源与 Intern-Decision 推理。权重只在对应 backend 被调用时加载。"""

from __future__ import annotations

import math
import os
import re
import sys
from pathlib import Path
from typing import Any

from .candidates import coerce_points, points_from_heatmap
from .schema import FeasibilityPoint, Observation

_SCORE = re.compile(r"s=([0-9]*\.?[0-9]+)")
_DEFAULT_CHECKPOINT = "/data/yinxin/models/Intern-Decision-4B"
_DEFAULT_CWP_ROOT = "/data/yinxin/temp/Discrete-Continuous-VLN"
_DEFAULT_DEMO = "/data/yinxin/temp/feasibility_demo"

# 与 cwp_candidates 相同的 (distance_m, angle_ccw_rad, score)。角度 0 档是 2π。
DEFAULT_CWP_POINTS: list[tuple[float, float, float]] = [
    (1.00, 2 * math.pi, 0.21),
    (2.25, 2 * math.pi * 110 / 120, 0.14),
    (0.75, 2 * math.pi * 90 / 120, 0.09),
]


class WaypointBackendError(RuntimeError):
    pass


class DecisionBackendError(RuntimeError):
    pass


class WaypointSource:
    """有 points 或 heatmap 时只做格式适配，不跑 TRM。"""

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, observation: Observation) -> list[FeasibilityPoint]:
        if observation.points is not None:
            return coerce_points(list(observation.points))
        if observation.heatmap is not None:
            return points_from_heatmap(observation.heatmap)
        self.calls += 1
        return self.generate(observation)

    def generate(self, observation: Observation) -> list[FeasibilityPoint]:
        raise WaypointBackendError("没有可行性点，也没有配置生成器")


class StubWaypointSource(WaypointSource):
    """不加载 Discrete-Continuous-VLN。输出格式与 cwp_candidates 相同。"""

    def __init__(self, points: list[tuple[float, float, float]] | None = None):
        super().__init__()
        self.points = list(points or DEFAULT_CWP_POINTS)

    def generate(self, observation: Observation) -> list[FeasibilityPoint]:
        del observation
        return coerce_points(self.points)


class AdapterWaypointSource(WaypointSource):
    """只解码已有的 CWP 峰值或 120×12 logits，不跑网络。"""

    def generate(self, observation: Observation) -> list[FeasibilityPoint]:
        del observation
        raise WaypointBackendError(
            "CWP_BACKEND=adapter 只接受 observation.points 或 heatmap，不会加载 TRM。"
        )


class TrmWaypointSource(WaypointSource):
    """走 feasibility_demo.load_cwp / cwp_candidates，底层是 Discrete-Continuous-VLN 的 waypoint predictor。"""

    def __init__(
        self,
        root: str | None = None,
        demo: str | None = None,
        device: str | None = None,
    ):
        super().__init__()
        self.root = Path(root or os.environ.get("CWP_ROOT", _DEFAULT_CWP_ROOT))
        self.demo = Path(demo or os.environ.get("FEASIBILITY_DEMO", _DEFAULT_DEMO))
        self.device = device or os.environ.get("CWP_DEVICE", "cpu")
        self._encoder: Any = None
        self._predictor: Any = None

    def generate(self, observation: Observation) -> list[FeasibilityPoint]:
        if observation.depth_views is None:
            raise WaypointBackendError(
                "CWP_BACKEND=trm 需要 observation.depth_views（12 张深度图）。"
                "没有深度时请传入 points 或 heatmap，生成器不会启动。"
            )
        try:
            import torch
        except ImportError as exc:
            raise WaypointBackendError(
                "当前解释器没有 torch，不能跑 Discrete-Continuous-VLN 前向。"
                "不要下载权重。测试请用 CWP_BACKEND=stub，或传入已有候选点。"
            ) from exc
        preview = _load_preview(self.demo)
        device = torch.device(self.device if self.device == "cpu" or torch.cuda.is_available() else "cpu")
        if self._encoder is None:
            self._encoder, self._predictor = preview.load_cwp(device)
        batch = preview._depth_batch(list(observation.depth_views)).to(device)
        with torch.no_grad():
            logits = self._predictor(self._encoder({"depth": batch}))
        tuples, _probs = preview.cwp_candidates(logits)
        return coerce_points(tuples)


class DecisionModel:
    def __init__(self) -> None:
        self.calls = 0

    def predict(self, request: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


class StubDecisionModel(DecisionModel):
    """按候选描述里的 CWP 分数选点，跳过 avoid。不加载 Intern-Decision-4B。"""

    model_id = "stub"

    def predict(self, request: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        question = request["questions"]["waypoint"]
        criteria: dict[str, str] = question["criteria"]
        labels = list(criteria)
        avoided = _avoided(request.get("state") or {})
        scored = [(label, _score(criteria[label])) for label in labels if label != "stop"]
        pool = [(label, score) for label, score in scored if int(label) not in avoided] or scored
        if not pool:
            chosen = "stop"
        else:
            chosen = max(pool, key=lambda item: (item[1], -int(item[0])))[0]
        probabilities = _peak(labels, chosen)
        text = _dump(request)
        return _envelope(self.model_id, "stub", chosen, probabilities, max(1, len(text) // 4), clause="continue")


class ScriptedDecisionModel(DecisionModel):
    """按给定标签依次作答，用于有界重试测试。"""

    model_id = "scripted"

    def __init__(self, choices: list[str], clauses: list[str] | None = None):
        super().__init__()
        self.choices = list(choices)
        self.clauses = list(clauses or [])

    def predict(self, request: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        labels = list(request["questions"]["waypoint"]["criteria"])
        chosen = self.choices.pop(0) if self.choices else labels[0]
        clause = self.clauses.pop(0) if self.clauses else "continue"
        probabilities = _peak(labels, chosen if chosen in labels else labels[0])
        return _envelope(self.model_id, "scripted", chosen, probabilities, 1, clause=clause)


class InternDecisionModel(DecisionModel):
    """懒加载 models/Intern-Decision-4B/inference.py 里的 DecisionEngine。"""

    def __init__(self, checkpoint: str | None = None, device: str | None = None):
        super().__init__()
        self.checkpoint = checkpoint or os.environ.get("INTERN_DECISION_CHECKPOINT", _DEFAULT_CHECKPOINT)
        self.device = device or os.environ.get("AGENT_DECISION_DEVICE", "cuda")
        self._engine: Any = None

    def predict(self, request: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        from .frame_shm import attach_image

        return self._load().predict(attach_image(request))

    def _load(self) -> Any:
        if self._engine is not None:
            return self._engine
        path = Path(self.checkpoint) / "inference.py"
        if not path.is_file():
            raise DecisionBackendError(f"找不到 Intern-Decision 推理脚本: {path}")
        try:
            from .jev_speed import load_decision_engine

            self._engine, _flags = load_decision_engine(
                self.checkpoint,
                device=self.device,
                dtype=os.environ.get("AGENT_DECISION_DTYPE", "bfloat16"),
            )
        except DecisionBackendError:
            raise
        except Exception as exc:
            raise DecisionBackendError(
                "Intern-Decision-4B 未能加载。确认 checkpoint、torch 和 transformers 可用后再设 "
                "AGENT_DECISION_BACKEND=hf。本进程不会下载权重。"
            ) from exc
        return self._engine


def _load_preview(demo: Path) -> Any:
    demo_dir = str(demo)
    if demo_dir not in sys.path:
        sys.path.insert(0, demo_dir)
    cwp_pkg = str(Path(os.environ.get("CWP_ROOT", _DEFAULT_CWP_ROOT)) / "waypoint_prediction")
    if cwp_pkg not in sys.path:
        sys.path.insert(0, cwp_pkg)
    try:
        import run_preview as preview
    except Exception as exc:
        raise WaypointBackendError(
            "无法导入 feasibility_demo/run_preview.py。trm 前向需要 torch、habitat 编码器和 CWP checkpoint。"
        ) from exc
    return preview


def _avoided(state: dict[str, Any]) -> set[int]:
    found: set[int] = set()
    for row in state.get("avoid") or []:
        if isinstance(row, dict) and row.get("i") is not None:
            found.add(int(row["i"]))
    return found


def _score(description: str) -> float:
    match = _SCORE.search(description)
    return float(match.group(1)) if match else 0.0


def _peak(labels: list[str], chosen: str) -> dict[str, float]:
    if chosen not in labels:
        # 非法标签仍放进分布，方便解析器拒绝并重试。
        labels = labels + [chosen]
    others = [label for label in labels if label != chosen]
    if not others:
        return {chosen: 1.0}
    share = 0.3 / len(others)
    probs = {label: share for label in others}
    probs[chosen] = 0.7
    return probs


def _envelope(
    model: str,
    backend: str,
    chosen: str,
    probabilities: dict[str, float],
    input_tokens: int,
    clause: str = "continue",
) -> dict[str, Any]:
    confidence = float(probabilities.get(chosen, 0.0))
    clause_label = clause if clause in {"continue", "done"} else "continue"
    other = "done" if clause_label == "continue" else "continue"
    return {
        "model": model,
        "backend": backend,
        "answers": {
            "clause": {
                "type": "choice",
                "probabilities": {clause_label: 0.8, other: 0.2},
                "confidence": 0.8,
                "choice": clause_label,
                "decision": clause_label,
                "source": backend,
            },
            "waypoint": {
                "type": "choice",
                "probabilities": probabilities,
                "confidence": confidence,
                "choice": chosen,
                "decision": chosen,
                "source": backend,
            },
        },
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": 1,
            "decision_count": 1,
        },
    }


def _dump(request: dict[str, Any]) -> str:
    import json

    return json.dumps(request, ensure_ascii=False, separators=(",", ":"))
