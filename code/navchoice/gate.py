"""条款门控：把“提前完成 / 提前停止”转换为 hold（保持）或 rejected-stop。

三条规则（与契约一致）：

1. 非末条款时，若“当前条款是否完成”判为 done 或模型选择 stop → 条款索引 +1 且 hold；
2. 末条款时，stop 仅在“当前条款是否完成”判为 done 时接受；
3. 其余情况接受模型选择并执行。

门控是**条款一致性检查**，不是置信度阈值：hold 时机器人不执行任何动作，在当前位置
重新观测并重新决策，因此可以自然切换到 recover 技能。
"""

from __future__ import annotations

from dataclasses import dataclass

#: 门控结果取值
GATE_ACCEPT: str = "accept"
GATE_HOLD_ADVANCE: str = "hold_advance"
GATE_REJECTED_STOP_HOLD: str = "rejected_stop_hold"
GATE_ACCEPT_STOP: str = "accept_stop"


@dataclass(frozen=True)
class GateOutcome:
    """一次门控判定结果。"""

    result: str
    clause_idx: int
    hold: bool
    rejected_stop: bool
    clause_advanced: bool
    accepted_stop: bool

    def to_dict(self) -> dict[str, object]:
        """序列化（决策日志/门控统计使用）。"""
        return {
            "result": self.result,
            "clause_idx": int(self.clause_idx),
            "hold": bool(self.hold),
            "rejected_stop": bool(self.rejected_stop),
            "clause_advanced": bool(self.clause_advanced),
            "accepted_stop": bool(self.accepted_stop),
        }


def apply_gate(clause_idx: int, n_clauses: int, done: bool, chosen_stop: bool) -> GateOutcome:
    """对一次决策执行条款门控。

    Args:
        clause_idx: 当前条款索引。
        n_clauses: 条款总数。
        done: 决策器对“当前条款是否完成”的二分类输出。
        chosen_stop: 决策器是否选择了 stop 选项。

    Returns:
        门控结果（含是否 hold / 被拒停 / 条款推进 / 接受停止）。
    """
    last = clause_idx >= n_clauses - 1
    if not last:
        if done or chosen_stop:
            return GateOutcome(
                result=GATE_HOLD_ADVANCE,
                clause_idx=min(clause_idx + 1, n_clauses - 1),
                hold=True,
                rejected_stop=False,
                clause_advanced=True,
                accepted_stop=False,
            )
        return GateOutcome(
            result=GATE_ACCEPT,
            clause_idx=clause_idx,
            hold=False,
            rejected_stop=False,
            clause_advanced=False,
            accepted_stop=False,
        )
    if chosen_stop:
        if done:
            return GateOutcome(
                result=GATE_ACCEPT_STOP,
                clause_idx=clause_idx,
                hold=False,
                rejected_stop=False,
                clause_advanced=False,
                accepted_stop=True,
            )
        return GateOutcome(
            result=GATE_REJECTED_STOP_HOLD,
            clause_idx=clause_idx,
            hold=True,
            rejected_stop=True,
            clause_advanced=False,
            accepted_stop=False,
        )
    return GateOutcome(
        result=GATE_ACCEPT,
        clause_idx=clause_idx,
        hold=False,
        rejected_stop=False,
        clause_advanced=False,
        accepted_stop=False,
    )
