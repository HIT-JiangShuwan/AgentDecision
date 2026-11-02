"""回合工作记忆：已执行 hop 的 {d, deg} 轨迹，外加碰撞条数。

不再用标点切分的 clause 当进度。请求里只出现 instruction / step / history，
和 cwp-id SFT 行一致。failure_streak 只给控制器做强制转向，不进 prompt。
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from .schema import (
    MAX_INSTRUCTION_CHARS,
    MAX_STORED_FAILURES,
    MAX_STORED_SELECTED,
    WaypointDecision,
)

_CLAUSE_SPLIT = re.compile(r"[.;]+")
MAX_CLAUSE_CHARS = 160
MAX_PROMPT_HISTORY = 24


class EpisodeMemory:
    def __init__(self, path: str | Path, *, persist: bool = True):
        self.path = Path(path)
        self.persist = persist
        self.durable: dict[str, Any] = _empty("", "")
        self.working: dict[str, Any] = {}

    @property
    def episode_id(self) -> str:
        return str(self.durable.get("episode_id") or "")

    @property
    def turn_count(self) -> int:
        return int(self.durable.get("turn_count") or 0)

    @property
    def failure_streak(self) -> int:
        return int(self.durable.get("failure_streak") or 0)

    def load_or_create(self, episode_id: str, instruction: str) -> None:
        if self.path.exists():
            self.durable = _sanitize(json.loads(self.path.read_text(encoding="utf-8")))
            self.durable["episode_id"] = episode_id
            if not self.durable.get("instruction_digest"):
                self.durable["instruction_digest"] = clip_head(instruction, MAX_INSTRUCTION_CHARS)
            return
        self.durable = _empty(episode_id, instruction)
        self.save()

    def reset(self, episode_id: str, instruction: str) -> None:
        self.durable = _empty(episode_id, instruction)
        self.working = {}
        self.save()

    def last_reason(self) -> str | None:
        last = self.durable.get("last")
        if not isinstance(last, dict):
            return None
        reason = str(last.get("reason") or "")
        return reason or None

    def prompt_history(self) -> list[dict[str, Any]]:
        rows = []
        for row in self.durable.get("selected") or []:
            if not isinstance(row, dict) or row.get("stop") or row.get("hold"):
                continue
            if row.get("d") is None or row.get("deg") is None:
                continue
            rows.append({"d": float(row["d"]), "deg": float(row["deg"])})
        return rows[-MAX_PROMPT_HISTORY:]

    def note_progress(self, moved_m: float) -> None:
        self.durable["failure_streak"] = 0
        self.durable["last"] = {
            "moved": round(float(moved_m), 2),
            "collided": False,
            "reason": "progress",
            "streak": 0,
        }
        self.save()

    def note_forced_turn(self, moved_m: float, collided: bool) -> None:
        if collided:
            streak = 1
            reason = "collision"
        else:
            streak = 0
            reason = "forced_turn"
        self.durable["failure_streak"] = streak
        self.durable["last"] = {
            "moved": round(float(moved_m), 2),
            "collided": bool(collided),
            "reason": reason,
            "streak": streak,
        }
        self.save()

    def begin_turn(self, step_id: int) -> None:
        self.working = {"step_id": step_id}

    def set_candidates(self, points: Any) -> None:
        del points

    def recall(self, points: Any = None) -> dict[str, Any]:
        del points
        payload: dict[str, Any] = {
            "instruction": self.durable.get("instruction_digest") or "",
        }
        history = self.prompt_history()
        if history:
            payload["history"] = history
        return payload

    def commit(self, decision: WaypointDecision) -> None:
        if decision.stop:
            row: dict[str, Any] = {"step": decision.step_id, "stop": True}
        elif decision.distance_m is not None and decision.angle_ccw_rad is not None:
            row = {
                "step": decision.step_id,
                "d": round(float(decision.distance_m), 2),
                "deg": round(_deg(decision.angle_ccw_rad), 1),
            }
        else:
            row = {"step": decision.step_id}
        row["c"] = round(decision.confidence, 3)
        if decision.index is not None:
            row["i"] = decision.index
        self.durable["selected"].append(row)
        if decision.fallback:
            self.durable["failures"].append(
                {
                    "step": decision.step_id,
                    "index": decision.index,
                    "deg": row.get("deg"),
                    "reason": "select-retries-exhausted",
                }
            )
            self._bump_failure("select-retries-exhausted")
        self.durable["turn_count"] = int(self.durable.get("turn_count") or 0) + 1
        self._truncate()
        self.working = {}
        self.save()

    def add_failure(self, step_id: int, index: int | None, reason: str, angle_deg: float | None = None) -> None:
        self.durable["failures"].append(
            {
                "step": step_id,
                "index": index,
                "deg": None if angle_deg is None else round(angle_deg, 1),
                "reason": clip_head(reason, 80),
            }
        )
        self._bump_failure(clip_head(reason, 80))
        self._truncate()
        self.save()

    def last_failure_step(self) -> int | None:
        if not self.durable["failures"]:
            return None
        return int(self.durable["failures"][-1]["step"])

    def save(self) -> None:
        if not self.persist:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.durable, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    def _bump_failure(self, reason: str) -> None:
        streak = int(self.durable.get("failure_streak") or 0) + 1
        self.durable["failure_streak"] = streak
        self.durable["last"] = {
            "moved": 0.0,
            "collided": reason == "collision",
            "reason": clip_head(reason, 80),
            "streak": streak,
        }

    def _truncate(self) -> None:
        selected = [_selected_store(row) for row in self.durable["selected"]]
        failures = [_failure_store(row) for row in self.durable["failures"]]
        self.durable["selected"] = selected[-MAX_STORED_SELECTED:]
        self.durable["failures"] = failures[-MAX_STORED_FAILURES:]
        self.durable["instruction_digest"] = clip_head(
            str(self.durable.get("instruction_digest") or ""),
            MAX_INSTRUCTION_CHARS,
        )


def clip_head(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def clip_tail(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[-limit:]


def split_clauses(instruction: str) -> list[str]:
    """专家标注仍按标点切句；推理不再用这个当进度。"""

    text = " ".join(str(instruction).split())
    parts = [part.strip(" ,") for part in _CLAUSE_SPLIT.split(text)]
    clauses = [clip_head(part, MAX_CLAUSE_CHARS) for part in parts if part]
    return clauses or [clip_head(text or "go", MAX_CLAUSE_CHARS)]


def _empty(episode_id: str, instruction: str) -> dict[str, Any]:
    return {
        "episode_id": episode_id,
        "instruction_digest": clip_head(instruction, MAX_INSTRUCTION_CHARS),
        "selected": [],
        "failures": [],
        "turn_count": 0,
        "failure_streak": 0,
        "last": {},
    }


def _sanitize(raw: dict[str, Any]) -> dict[str, Any]:
    selected = [_selected_store(row) for row in raw.get("selected") or [] if isinstance(row, dict)]
    failures = [_failure_store(row) for row in raw.get("failures") or [] if isinstance(row, dict)]
    digest = clip_head(str(raw.get("instruction_digest") or ""), MAX_INSTRUCTION_CHARS)
    last = raw.get("last") if isinstance(raw.get("last"), dict) else {}
    return {
        "episode_id": str(raw.get("episode_id") or ""),
        "instruction_digest": digest,
        "selected": selected[-MAX_STORED_SELECTED:],
        "failures": failures[-MAX_STORED_FAILURES:],
        "turn_count": int(raw.get("turn_count") or 0),
        "failure_streak": int(raw.get("failure_streak") or last.get("streak") or 0),
        "last": _last_view(last) or {},
    }


def _last_view(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict) or not raw.get("reason"):
        return {}
    return {
        "moved": raw.get("moved", 0),
        "collided": bool(raw.get("collided")),
        "reason": clip_head(str(raw.get("reason") or ""), 80),
        "streak": int(raw.get("streak") or 0),
    }


def _selected_store(row: dict[str, Any]) -> dict[str, Any]:
    if row.get("stop"):
        return {"step": int(row.get("step") or 0), "stop": True, "c": row.get("c")}
    stored: dict[str, Any] = {"step": int(row.get("step") or 0), "c": row.get("c")}
    if row.get("d") is not None:
        stored["d"] = row.get("d")
    if row.get("deg") is not None:
        stored["deg"] = row.get("deg")
    if row.get("i") is not None:
        stored["i"] = row.get("i")
    return stored


def _failure_store(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": int(row.get("step") or 0),
        "index": row.get("index", row.get("i")),
        "deg": row.get("deg"),
        "reason": clip_head(str(row.get("reason") or "failed"), 80),
    }


def _deg(angle_rad: float) -> float:
    return math.degrees(angle_rad) % 360.0
