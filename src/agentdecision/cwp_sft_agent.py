"""与 cwp-val-unseen SFT JSONL 同一套选点信封：只问 waypoint，键是峰下标。"""

from __future__ import annotations

from typing import Any

from .candidates import body_to_world, coerce_points
from .jev import CWP_WAYPOINT, DecisionParseError, _pano_instruction_suffix, indexed_criteria, parse_choice, request_chars
from .schema import FeasibilityPoint, Observation, TurnRecord, WaypointDecision

ANSWER_SYMBOLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def symbol_map(criteria: dict[str, str]) -> dict[str, str]:
    """选项键按书写顺序映射到 A/B/C…，与 Intern-Decision compile_row 相同。"""

    return {key: ANSWER_SYMBOLS[index] for index, key in enumerate(criteria)}


def reverse_symbol_map(criteria: dict[str, str]) -> dict[str, str]:
    return {symbol: key for key, symbol in symbol_map(criteria).items()}


def build_sft_request(
    *,
    instruction: str,
    step: int,
    history: list[dict[str, Any]],
    points: list[FeasibilityPoint],
    image_path: str,
) -> dict[str, Any]:
    state: dict[str, Any] = {"instruction": instruction, "step": step}
    if history:
        state["history"] = list(history)
    return {
        "state": state,
        "questions": {
            "waypoint": {
                "type": "choice",
                "instructions": CWP_WAYPOINT + _pano_instruction_suffix(),
                "criteria": indexed_criteria(points),
            },
        },
        "images": [image_path],
    }


def mapping_record(request: dict[str, Any], response: dict[str, Any] | None = None) -> dict[str, Any]:
    criteria = dict(request["questions"]["waypoint"]["criteria"])
    forward = symbol_map(criteria)
    backward = reverse_symbol_map(criteria)
    record: dict[str, Any] = {
        "keys": list(criteria),
        "forward": forward,
        "backward": backward,
        "questions": list(request["questions"]),
    }
    if response is not None:
        answer = (response.get("answers") or {}).get("waypoint") or {}
        choice = str(answer.get("decision", answer.get("choice") or ""))
        probs = {str(key): float(value) for key, value in (answer.get("probabilities") or {}).items()}
        record["choice"] = choice
        record["choice_symbol"] = forward.get(choice)
        record["probability_keys"] = list(probs)
        if set(probs) != set(criteria) and not (response.get("probabilities_unavailable") is True and not probs):
            raise ValueError(f"概率键 {sorted(probs)} 与选项键 {list(criteria)} 不一致")
        if choice and choice not in criteria:
            raise ValueError(f"choice {choice!r} 不在选项 {list(criteria)} 里")
        if backward.get(forward.get(choice, "")) != choice:
            raise ValueError(f"反映射失败: {choice} -> {forward.get(choice)} -> {backward.get(forward.get(choice, ''))}")
    return record


class CwpSftAgent:
    """训练时的选点 harness：不 shuffle、不加 clause、历史保留 i/d/deg。"""

    def __init__(self, model: Any):
        self.model = model
        self.memory = None
        self.last_request: dict[str, Any] | None = None
        self.last_mapping: dict[str, Any] | None = None
        self._history: list[dict[str, Any]] = []
        self._logged_mapping = False

    def reset(self, episode_id: str, instruction: str) -> None:
        del episode_id, instruction
        self._history = []

    def step(self, observation: Observation) -> WaypointDecision:
        points = coerce_points(list(observation.points or []))
        if not points:
            raise ValueError("CWP 没有给出离散点")
        if not observation.rgb_path:
            raise ValueError("SFT harness 必须走 JPEG，不能用共享内存")
        request = build_sft_request(
            instruction=observation.instruction,
            step=len(self._history),
            history=self._history,
            points=points,
            image_path=observation.rgb_path,
        )
        self.last_request = request
        by_index = {point.index: point for point in points}
        allowed = set(by_index) | {"stop"}
        allowed_keys = {str(key) for key in allowed}
        try:
            response = self.model.predict(request)
            label, confidence, probabilities, model_name = parse_choice(response, allowed_keys)
            mapping = mapping_record(request, response)
            source = "model"
            fallback = False
        except (DecisionParseError, KeyError, TypeError, ValueError):
            fallback_point = max(points, key=lambda point: (point.score, -point.index))
            label = str(fallback_point.index)
            total = sum(point.score for point in points) or 1.0
            confidence = float(fallback_point.score) / total
            probabilities = {str(point.index): float(point.score) / total for point in points}
            model_name = "fallback"
            mapping = mapping_record(request)
            source = "cwp-score"
            fallback = True
            response = None
        if not self._logged_mapping:
            print(f"sft_mapping {mapping}", flush=True)
            self._logged_mapping = True
        self.last_mapping = mapping
        decision = _decision_from_label(
            observation=observation,
            label=label,
            by_index=by_index,
            confidence=confidence,
            probabilities=probabilities,
            source=source,
            fallback=fallback,
            prompt_chars=request_chars(request),
            jev_model=model_name,
        )
        if not decision.stop and decision.index is not None:
            compact = by_index[decision.index].compact()
            self._history.append({"d": compact["d"], "deg": compact["deg"]})
        return decision


def _decision_from_label(
    *,
    observation: Observation,
    label: str,
    by_index: dict[int, FeasibilityPoint],
    confidence: float,
    probabilities: dict[str, float],
    source: str,
    fallback: bool,
    prompt_chars: int,
    jev_model: str,
) -> WaypointDecision:
    if label == "stop":
        return WaypointDecision(
            episode_id=observation.episode_id,
            step_id=int(observation.step_id or 0),
            stop=True,
            index=None,
            distance_m=None,
            angle_ccw_rad=None,
            forward_m=None,
            left_m=None,
            world=None,
            confidence=confidence,
            probabilities=probabilities,
            explanation="选择停止：指令终点已经到达，不再取可行性点。",
            phase="select",
            source=source,
            fallback=fallback,
            prompt_chars=prompt_chars,
            jev_model=jev_model,
            turns=(TurnRecord("select", 1),),
        )
    point = by_index[int(label)]
    world = None
    if observation.position is not None and observation.forward is not None:
        world = body_to_world(observation.position, observation.forward, point.forward_m, point.left_m)
    compact = point.compact()
    return WaypointDecision(
        episode_id=observation.episode_id,
        step_id=int(observation.step_id or 0),
        stop=False,
        index=point.index,
        distance_m=point.distance_m,
        angle_ccw_rad=point.angle_ccw_rad,
        forward_m=point.forward_m,
        left_m=point.left_m,
        world=world,
        confidence=confidence,
        probabilities=probabilities,
        explanation=(
            f"选择可行性点。索引 {point.index}，距离 {compact['d']:.2f} m，"
            f"逆时针 {compact['deg']:.1f}°。"
        ),
        phase="select",
        source=source,
        fallback=fallback,
        prompt_chars=prompt_chars,
        jev_model=jev_model,
        turns=(TurnRecord("select", 1),),
    )
