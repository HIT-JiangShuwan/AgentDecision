"""技能提示（select / recover / stop-check）与条款切分、指令解析。

技能三选一规则（与契约/现有技术文献 §3.3 一致）：

* 进度正常且非末条款 → ``select``；
* 发生碰撞 / 停滞 / 非法标签重投耗尽 / 被拒 stop 之后 → ``recover``；
* 末条款且上一步执行成功 → ``stop-check``。

每次请求只注入一个技能文本，其余技能不进入请求（单技能提示注入）。
"""

from __future__ import annotations

from dataclasses import dataclass

from .scenes import CLASS_TO_ROOM

#: 技能名（顺序即索引）
SKILL_NAMES: tuple[str, ...] = ("select", "recover", "stop-check")

#: 技能提示文本（供决策器/附图使用；Jev-Lite 用技能 one-hot 表示）
SKILL_TEXTS: dict[str, str] = {
    "select": (
        "技能：选择。阅读当前条款，从闭集选项中选择最能推进当前条款完成的下一个候选路点；"
        "只允许选择给定选项之一，不生成自由文本动作。"
    ),
    "recover": (
        "技能：恢复。上一步执行发生碰撞或停滞，请结合被避开的方向与当前可用峰值，"
        "选择一个能使机器人脱离异常状态的候选路点；如果没有安全选项则保持不动。"
    ),
    "stop-check": (
        "技能：停止检查。当前处于末条款，请判断当前条款是否完成；"
        "若已完成请选择 stop，否则选择继续接近目标的路点。"
    ),
}

#: 地标词 -> 类别号（长词优先匹配）
LANDMARK_WORDS: tuple[tuple[str, int], ...] = (
    ("厨房台面", 4),
    ("阳台栏", 8),
    ("楼梯", 9),
    ("衣柜", 7),
    ("书架", 6),
    ("餐桌", 3),
    ("沙发", 2),
    ("床", 5),
)

#: 房间词 -> 类别号
ROOM_WORDS: tuple[tuple[str, int], ...] = (
    ("客厅", 2),
    ("餐厅", 3),
    ("厨房", 4),
    ("卧室", 5),
    ("书房", 6),
    ("衣帽间", 7),
    ("阳台", 8),
    ("楼梯间", 9),
)

#: 方位词（顺序即 one-hot 索引）
DIRECTION_WORDS: tuple[str, ...] = ("左转", "右转", "直行", "穿过", "进入", "停下")

#: 条款分隔符
CLAUSE_SEPARATORS: tuple[str, ...] = ("。", "；", ";")


@dataclass(frozen=True)
class ClauseInfo:
    """一个条款的解析结果（仅来自指令文本）。"""

    text: str
    landmark_class: int = -1
    room_class: int = -1
    direction_idx: int = -1
    is_stop: bool = False

    def to_dict(self) -> dict[str, object]:
        """序列化。"""
        return {
            "text": self.text,
            "landmark_class": int(self.landmark_class),
            "room_class": int(self.room_class),
            "direction_idx": int(self.direction_idx),
            "is_stop": bool(self.is_stop),
        }


@dataclass(frozen=True)
class InstructionInfo:
    """一条指令的结构化解析结果。"""

    text: str
    clauses: tuple[ClauseInfo, ...]
    goal_class: int

    @property
    def n_clauses(self) -> int:
        """条款数。"""
        return len(self.clauses)

    def to_dict(self) -> dict[str, object]:
        """序列化。"""
        return {
            "text": self.text,
            "n_clauses": int(self.n_clauses),
            "goal_class": int(self.goal_class),
            "clauses": [c.to_dict() for c in self.clauses],
        }


def split_clauses(instruction: str) -> list[str]:
    """按 。；; 切分指令为条款列表（过滤空串）。"""
    text = instruction
    for sep in CLAUSE_SEPARATORS[1:]:
        text = text.replace(sep, "。")
    return [part.strip() for part in text.split("。") if part.strip()]


def parse_clause(text: str) -> ClauseInfo:
    """解析单个条款：地标词、房间词、方位词、是否停下。"""
    landmark_class = -1
    for word, cid in LANDMARK_WORDS:
        if word in text:
            landmark_class = cid
            break
    room_class = -1
    for word, cid in ROOM_WORDS:
        if word in text:
            room_class = cid
            break
    direction_idx = -1
    for i, word in enumerate(DIRECTION_WORDS):
        if word in text:
            direction_idx = i
            break
    return ClauseInfo(
        text=text,
        landmark_class=landmark_class,
        room_class=room_class,
        direction_idx=direction_idx,
        is_stop=("停下" in text),
    )


def parse_instruction(instruction: str) -> InstructionInfo:
    """解析整条指令；末条款地标（或房间）词作为目标类别。"""
    clauses = tuple(parse_clause(part) for part in split_clauses(instruction))
    goal_class = -1
    for clause in reversed(clauses):
        if clause.landmark_class >= 0:
            goal_class = clause.landmark_class
            break
        if clause.room_class >= 0:
            goal_class = clause.room_class
            break
    return InstructionInfo(text=instruction, clauses=clauses, goal_class=goal_class)


def current_clause_class(info: InstructionInfo, clause_idx: int) -> int:
    """当前条款引用的地标类别号（无则 -1）。"""
    if not info.clauses:
        return -1
    idx = min(max(clause_idx, 0), len(info.clauses) - 1)
    clause = info.clauses[idx]
    if clause.landmark_class >= 0:
        return clause.landmark_class
    return clause.room_class


def current_direction_idx(info: InstructionInfo, clause_idx: int) -> int:
    """当前条款的方位词索引（无则 0=左转? 用 -1 表示未知）。"""
    if not info.clauses:
        return -1
    idx = min(max(clause_idx, 0), len(info.clauses) - 1)
    return info.clauses[idx].direction_idx


def select_skill(
    clause_idx: int,
    n_clauses: int,
    last_result: int,
    fail_streak: int,
    fallback_exhausted: bool,
    just_rejected_stop: bool,
    prev_action_ok: bool,
) -> str:
    """按规则三选一技能。

    Args:
        clause_idx: 当前条款索引。
        n_clauses: 条款总数。
        last_result: 0=成功、1=碰撞、2=停滞。
        fail_streak: 连续失败次数。
        fallback_exhausted: 上一步是否发生非法标签重投耗尽。
        just_rejected_stop: 上一步是否刚被门控拒绝 stop。
        prev_action_ok: 上一步执行是否成功。
    """
    if last_result in (1, 2) or fail_streak > 0 or fallback_exhausted or just_rejected_stop:
        return "recover"
    if clause_idx >= n_clauses - 1 and prev_action_ok:
        return "stop-check"
    return "select"


def skill_index(skill: str) -> int:
    """技能名 -> one-hot 索引。"""
    return SKILL_NAMES.index(skill)


def room_name_of_class(class_id: int) -> str:
    """类别号 -> 房间名（供附图/日志使用）。"""
    return CLASS_TO_ROOM.get(class_id, "")
