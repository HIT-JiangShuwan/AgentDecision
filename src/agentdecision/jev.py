"""把当前候选点编成 Intern-Decision / Jev 的 state + choice，并解析应答信封。"""

from __future__ import annotations

import json
import os
from typing import Any

from .schema import MAX_CHOICE_OPTIONS, FeasibilityPoint

CWP_WAYPOINT = (
    "Follow the instruction. Pick the waypoint that continues it. "
    "Choose stop when the destination is reached."
)
CWP_PANO_ONLY_HINT = (
    " The image is a 360-degree equirectangular RGB around the agent; "
    "the left side is left, the right side is right, and the vertical edges meet behind the agent."
)
CWP_STOP = "Stop. The instruction destination is already reached."


class DecisionParseError(ValueError):
    def __init__(self, choice: str):
        super().__init__(choice)
        self.choice = choice


def indexed_criteria(points: list[FeasibilityPoint]) -> dict[str, str]:
    """键是峰下标，stop 在最后。"""

    criteria: dict[str, str] = {}
    for point in sorted(points, key=lambda item: item.index):
        compact = point.compact()
        criteria[str(point.index)] = (
            f"d={compact['d']:.2f} deg={compact['deg']:.1f} "
            f"f={compact['f']:.2f} l={compact['l']:.2f} s={compact['s']:.4f} v={compact['v']}"
        )
    criteria["stop"] = CWP_STOP
    return criteria


def _pano_instruction_suffix() -> str:
    raw = (os.environ.get("JEV_PANO") or "").strip().lower()
    if raw in {"replace", "only", "pano"}:
        return CWP_PANO_ONLY_HINT
    return ""


def public_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """与 cwp-id 训练行相同：只留 {d, deg}。"""

    cleaned = []
    for item in history:
        if not isinstance(item, dict) or "d" not in item or "deg" not in item:
            continue
        cleaned.append({"d": item["d"], "deg": item["deg"]})
    return cleaned


def build_request(
    *,
    state: dict[str, Any],
    points: list[FeasibilityPoint],
    skill: Any = None,
    retry_note: str | None = None,
    image_path: str | None = None,
    image_shm: dict[str, Any] | None = None,
) -> dict[str, Any]:
    del skill
    ranked = sorted(points, key=lambda point: point.score, reverse=True)[: MAX_CHOICE_OPTIONS - 1]
    ordered = sorted(ranked, key=lambda point: point.index)
    payload: dict[str, Any] = {
        "instruction": str(state.get("instruction") or ""),
        "step": int(state.get("step") or 0),
    }
    history = public_history(list(state.get("history") or []))
    if history:
        payload["history"] = history
    if retry_note:
        payload["retry"] = retry_note
    request: dict[str, Any] = {
        "state": payload,
        "questions": {
            "waypoint": {
                "type": "choice",
                "instructions": CWP_WAYPOINT + _pano_instruction_suffix(),
                "criteria": indexed_criteria(ordered),
            },
        },
    }
    if image_shm is not None:
        request["image_shm"] = dict(image_shm)
    elif image_path:
        request["images"] = [image_path]
    _reject_marker(request)
    return request


def parse_choice(response: dict[str, Any], allowed: set[str]) -> tuple[str, float, dict[str, float], str]:
    answers = response.get("answers")
    if not isinstance(answers, dict) or "waypoint" not in answers:
        raise DecisionParseError("")
    answer = answers["waypoint"]
    if not isinstance(answer, dict):
        raise DecisionParseError("")
    label = answer.get("decision", answer.get("choice"))
    if label is None:
        raise DecisionParseError("")
    label = str(label)
    if label not in allowed:
        raise DecisionParseError(label)
    probs = answer.get("probabilities") or {}
    if not isinstance(probs, dict):
        probs = {}
    probabilities = {str(key): float(value) for key, value in probs.items()}
    confidence = float(answer.get("confidence") or probabilities.get(label) or 0.0)
    model = str(response.get("model") or "")
    return label, confidence, probabilities, model


def request_chars(request: dict[str, Any]) -> int:
    return len(json.dumps(request, ensure_ascii=False, separators=(",", ":")))


def _reject_marker(request: dict[str, Any]) -> None:
    blob = json.dumps(request, ensure_ascii=False)
    if "<decision>" in blob:
        raise ValueError("state 或 skill 含有 Intern-Decision 保留标记 <decision>")
