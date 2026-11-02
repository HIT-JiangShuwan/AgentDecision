"""两个 turn：可行性点生成，然后 Intern-Decision 在这些点里做一次 choice。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .backends import (
    AdapterWaypointSource,
    DecisionBackendError,
    DecisionModel,
    InternDecisionModel,
    StubDecisionModel,
    StubWaypointSource,
    TrmWaypointSource,
    WaypointBackendError,
    WaypointSource,
)
from .candidates import body_to_world
from .jev import DecisionParseError, build_request, parse_choice, request_chars
from .memory import EpisodeMemory, clip_head
from .schema import (
    MAX_FEASIBILITY_ATTEMPTS,
    MAX_INSTRUCTION_CHARS,
    MAX_SELECT_ATTEMPTS,
    FeasibilityPoint,
    Observation,
    TurnRecord,
    WaypointDecision,
)
from .skills import SkillCatalog, phase_for

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class AgentConfig:
    memory_root: Path
    skills_root: Path
    max_select_attempts: int = MAX_SELECT_ATTEMPTS
    include_images: bool = False
    persist_memory: bool = True


class FeasibilityTurn:
    """只跑几何适配或 CWP。失败最多再试一次，并且不调用决策模型。"""

    def __init__(self, source: WaypointSource):
        self.source = source

    def run(self, observation: Observation) -> tuple[list[FeasibilityPoint], TurnRecord]:
        last: Exception | None = None
        for attempt in range(1, MAX_FEASIBILITY_ATTEMPTS + 1):
            try:
                points = self.source.predict(observation)
            except WaypointBackendError:
                raise
            if points:
                return points, TurnRecord("feasibility", attempt)
            last = WaypointBackendError("可行性点为空")
        raise WaypointBackendError("可行性点生成在有限次尝试后仍为空") from last


class SelectTurn:
    """同一批候选点上调用决策模型。非法标签只重试有限次，不重新编码热图。"""

    def __init__(self, model: DecisionModel, max_attempts: int):
        self.model = model
        self.max_attempts = max_attempts
        self.requests: list[dict[str, Any]] = []

    def run(
        self,
        *,
        observation: Observation,
        points: list[FeasibilityPoint],
        skill: Any = None,
        state: dict[str, Any],
        phase: str = "select",
        image_path: str | None = None,
        image_shm: dict[str, Any] | None = None,
    ) -> tuple[WaypointDecision, TurnRecord]:
        del skill
        self.requests = []
        allowed = {str(point.index) for point in points} | {"stop"}
        by_index = {point.index: point for point in points}
        note: str | None = None
        last_choice = ""
        for attempt in range(1, self.max_attempts + 1):
            request = build_request(
                state=state,
                points=points,
                retry_note=note,
                image_path=image_path,
                image_shm=image_shm,
            )
            self.requests.append(request)
            try:
                response = self.model.predict(request)
                label, confidence, probabilities, model_name = parse_choice(response, allowed)
            except (DecisionParseError, DecisionBackendError, KeyError, TypeError, ValueError) as exc:
                last_choice = getattr(exc, "choice", "") or ""
                note = f"invalid:{last_choice or type(exc).__name__}"
                continue
            decision = _decision_from_label(
                observation=observation,
                label=label,
                by_index=by_index,
                confidence=confidence,
                probabilities=probabilities,
                phase=phase,
                source="model",
                fallback=False,
                prompt_chars=request_chars(request),
                jev_model=model_name,
                attempts=attempt,
            )
            return decision, TurnRecord("select", attempt)
        fallback = _fallback_point(points)
        request = self.requests[-1] if self.requests else {"state": state, "questions": {}}
        total = sum(point.score for point in points) or 1.0
        decision = _decision_from_label(
            observation=observation,
            label=str(fallback.index),
            by_index=by_index,
            confidence=float(fallback.score) / total,
            probabilities={str(point.index): float(point.score) / total for point in points},
            phase=phase,
            source="cwp-score",
            fallback=True,
            prompt_chars=request_chars(request),
            jev_model="fallback",
            attempts=self.max_attempts,
        )
        return decision, TurnRecord("select", self.max_attempts)


class DecisionAgent:
    def __init__(self, source: WaypointSource, model: DecisionModel, config: AgentConfig):
        self.source = source
        self.model = model
        self.config = config
        self.skills = SkillCatalog(config.skills_root)
        self.feasibility = FeasibilityTurn(source)
        self.select = SelectTurn(model, config.max_select_attempts)
        self.memory: EpisodeMemory | None = None
        self.last_request: dict[str, Any] | None = None

    def reset(self, episode_id: str, instruction: str) -> None:
        self.memory = EpisodeMemory(
            self.config.memory_root / episode_id / "memory.json",
            persist=self.config.persist_memory,
        )
        self.memory.reset(episode_id, instruction)

    def step(self, observation: Observation) -> WaypointDecision:
        memory = self._memory_for(observation)
        step_id = observation.step_id if observation.step_id is not None else memory.turn_count
        observation.step_id = step_id
        if observation.instruction.strip():
            memory.durable["instruction_digest"] = clip_head(observation.instruction, MAX_INSTRUCTION_CHARS)
        memory.begin_turn(step_id)
        points, feasibility_turn = self.feasibility.run(observation)
        memory.set_candidates(points)
        phase = phase_for()
        state = _state(observation, memory, points)
        decision, select_turn = self.select.run(
            observation=observation,
            points=points,
            state=state,
            phase=phase,
            image_path=None if observation.image_shm is not None else _image(observation, self.config.include_images),
            image_shm=observation.image_shm,
        )
        decision = WaypointDecision(
            episode_id=decision.episode_id,
            step_id=step_id,
            stop=decision.stop,
            index=decision.index,
            distance_m=decision.distance_m,
            angle_ccw_rad=decision.angle_ccw_rad,
            forward_m=decision.forward_m,
            left_m=decision.left_m,
            world=decision.world,
            confidence=decision.confidence,
            probabilities=decision.probabilities,
            explanation=decision.explanation,
            phase=phase,
            source=decision.source,
            fallback=decision.fallback,
            prompt_chars=decision.prompt_chars,
            jev_model=decision.jev_model,
            turns=(feasibility_turn, select_turn),
            hold=False,
            clause="continue",
        )
        self.last_request = self.select.requests[-1] if self.select.requests else None
        memory.commit(decision)
        return decision

    def record_failure(self, index: int | None, reason: str, angle_deg: float | None = None) -> None:
        if self.memory is None:
            raise RuntimeError("先 step 或 reset，再记录失败")
        if "step_id" in self.memory.working:
            step_id = int(self.memory.working["step_id"])
        else:
            step_id = max(0, self.memory.turn_count - 1)
        self.memory.add_failure(step_id, index, reason, angle_deg)

    def note_progress(self, moved_m: float) -> None:
        if self.memory is None:
            raise RuntimeError("先 step 或 reset，再记录进展")
        self.memory.note_progress(moved_m)

    def note_forced_turn(self, moved_m: float, collided: bool) -> None:
        if self.memory is None:
            raise RuntimeError("先 step 或 reset，再记录转向")
        self.memory.note_forced_turn(moved_m, collided)

    def _memory_for(self, observation: Observation) -> EpisodeMemory:
        path = self.config.memory_root / observation.episode_id / "memory.json"
        if self.memory is None or self.memory.path != path:
            self.memory = EpisodeMemory(path, persist=self.config.persist_memory)
            self.memory.load_or_create(observation.episode_id, observation.instruction)
        return self.memory


def build_agent(memory_root: str | Path, skills_root: str | Path | None = None) -> DecisionAgent:
    root = Path(skills_root) if skills_root is not None else _PACKAGE_ROOT / "skills"
    config = AgentConfig(
        memory_root=Path(memory_root),
        skills_root=root,
        max_select_attempts=int(os.environ.get("AGENT_DECISION_SELECT_ATTEMPTS", MAX_SELECT_ATTEMPTS)),
        include_images=os.environ.get("AGENT_DECISION_IMAGES", "") == "1",
    )
    decision_name = os.environ.get("AGENT_DECISION_BACKEND", "stub")
    if decision_name == "hf":
        model: DecisionModel = InternDecisionModel()
    elif decision_name == "stub":
        model = StubDecisionModel()
    else:
        raise DecisionBackendError("AGENT_DECISION_BACKEND 只能是 stub 或 hf")
    cwp_name = os.environ.get("CWP_BACKEND", "stub")
    if cwp_name == "trm":
        source: WaypointSource = TrmWaypointSource()
    elif cwp_name == "adapter":
        source = AdapterWaypointSource()
    elif cwp_name == "stub":
        source = StubWaypointSource()
    else:
        raise WaypointBackendError("CWP_BACKEND 只能是 stub、adapter 或 trm")
    return DecisionAgent(source, model, config)


def _state(observation: Observation, memory: EpisodeMemory, points: list[FeasibilityPoint]) -> dict[str, Any]:
    del points
    payload = {
        "instruction": clip_head(observation.instruction, MAX_INSTRUCTION_CHARS),
        "step": observation.step_id,
    }
    history = memory.prompt_history()
    if history:
        payload["history"] = history
    return payload


def _image(observation: Observation, include: bool) -> str | None:
    if not include or not observation.rgb_path:
        return None
    path = Path(observation.rgb_path)
    if not path.is_file():
        return None
    return str(path)


def _fallback_point(points: list[FeasibilityPoint]) -> FeasibilityPoint:
    return max(points, key=lambda point: (point.score, -point.index))


def _decision_from_label(
    *,
    observation: Observation,
    label: str,
    by_index: dict[int, FeasibilityPoint],
    confidence: float,
    probabilities: dict[str, float],
    phase: str,
    source: str,
    fallback: bool,
    prompt_chars: int,
    jev_model: str,
    attempts: int,
    clause: str = "continue",
) -> WaypointDecision:
    del attempts
    if label == "stop":
        explanation = "选择停止：指令终点已经到达，不再取可行性点。"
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
            explanation=explanation,
            phase=phase,
            source=source,
            fallback=fallback,
            prompt_chars=prompt_chars,
            jev_model=jev_model,
            clause=clause,
        )
    point = by_index[int(label)]
    world = None
    if observation.position is not None and observation.forward is not None:
        world = body_to_world(observation.position, observation.forward, point.forward_m, point.left_m)
    compact = point.compact()
    prefix = "选点重试已用尽，改用 CWP 最高分点。" if fallback else "选择可行性点。"
    explanation = (
        f"{prefix}索引 {point.index}，距离 {compact['d']:.2f} m，"
        f"逆时针 {compact['deg']:.1f}°，前向 {compact['f']:.2f} m，"
        f"左侧 {compact['l']:.2f} m，CWP 分数 {compact['s']:.4f}。"
    )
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
        explanation=explanation,
        phase=phase,
        source=source,
        fallback=fallback,
        prompt_chars=prompt_chars,
        jev_model=jev_model,
        clause=clause,
    )


def _recast(decision: WaypointDecision, **changes: Any) -> WaypointDecision:
    payload = {
        "episode_id": decision.episode_id,
        "step_id": decision.step_id,
        "stop": decision.stop,
        "index": decision.index,
        "distance_m": decision.distance_m,
        "angle_ccw_rad": decision.angle_ccw_rad,
        "forward_m": decision.forward_m,
        "left_m": decision.left_m,
        "world": decision.world,
        "confidence": decision.confidence,
        "probabilities": decision.probabilities,
        "explanation": decision.explanation,
        "phase": decision.phase,
        "source": decision.source,
        "fallback": decision.fallback,
        "prompt_chars": decision.prompt_chars,
        "jev_model": decision.jev_model,
        "turns": decision.turns,
        "hold": decision.hold,
        "clause": decision.clause,
    }
    payload.update(changes)
    return WaypointDecision(**payload)
