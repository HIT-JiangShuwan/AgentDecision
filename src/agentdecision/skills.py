"""只加载当前 turn 需要的一份 skill，不把目录里的其余正文放进请求。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .schema import MAX_SKILL_CHARS


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    phase: str
    content: str


class SkillCatalog:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._by_phase: dict[str, Skill] = {}
        self.refresh()

    def refresh(self) -> None:
        found: dict[str, Skill] = {}
        if not self.root.exists():
            self._by_phase = found
            return
        for path in sorted(self.root.glob("*/SKILL.md")):
            skill = _load(path)
            found[skill.phase] = skill
        self._by_phase = found

    def for_phase(self, phase: str) -> Skill:
        try:
            return self._by_phase[phase]
        except KeyError as exc:
            known = ", ".join(sorted(self._by_phase)) or "无"
            raise KeyError(f"没有阶段 {phase} 的 skill，已有: {known}") from exc

    def phases(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_phase))


def phase_for(*, last_reason: str | None = None, on_last_clause: bool = False) -> str:
    """推理不再按子句切 skill。参数只为兼容旧调用。"""

    del last_reason, on_last_clause
    return "select"


def _load(path: Path) -> Skill:
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---\n"):
        raise ValueError(f"{path} 缺少 frontmatter")
    _, frontmatter, content = raw.split("---", 2)
    meta: dict[str, str] = {}
    for line in frontmatter.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip()
    name = meta.get("name") or ""
    phase = meta.get("phase") or ""
    description = meta.get("description") or ""
    if not name or not phase or not description:
        raise ValueError(f"{path} 需要 name、phase、description")
    text = " ".join(content.split())
    if len(text) > MAX_SKILL_CHARS:
        text = text[: MAX_SKILL_CHARS - 1] + "…"
    return Skill(name=name, description=description, phase=phase, content=text)
