"""系统封装：CwpJevAgent（主方法闭环）与全部消融变体。

闭环一次决策的流程（与契约一致）：

1. 观测：前向渲染 360° 深度全景 / 语义 + 前视 16 维特征；
2. CWP：生成 120×12 热图并 NMS 得到 ≤5 峰值（渲染+热图+NMS 计时）；
3. 技能选择：按规则在 select / recover / stop-check 中三选一；
4. Jev：闭集选项特征 + 两问一次前向（选项 softmax + 条款完成概率）并计时；
5. 条款门控：accept / hold（条款推进）/ rejected-stop + hold / accept-stop；
6. 执行：1 m 限幅执行器；失败累计、连续 3 次失败无模型左转 90°、无峰值左转 30°；
7. 循环直到接受 stop、环境步数上限或决策数上限。

消融变体通过 :data:`METHOD_CONFIG` 切换：CWP-only（最高分峰值贪心）、no-gate（接受
任意 stop）、no-skill（单一技能）、no-Jev（随机合法峰值）、geodesic-label / only-SFT
（不同训练标签 / 不跑 DAPO）、no-1m-cap（不限制 1 m 执行上限）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import Config
from .cwp import Peak, propose_peaks
from .env import PolarNavSim
from .episodes import Episode
from .gate import GateOutcome, GATE_ACCEPT, GATE_ACCEPT_STOP, GATE_HOLD_ADVANCE, GATE_REJECTED_STOP_HOLD
from .jev import (
    AgentState,
    JevLiteModel,
    build_option_matrix,
    choose_with_fallback,
    make_context,
    option_strings,
    predict_pair,
)
from .scenes import Scene
from .skills import parse_instruction, select_skill


@dataclass(frozen=True)
class PolicyVariant:
    """一个消融变体的行为开关。"""

    name: str
    policy: str = "jev"  # jev / cwp / random
    gate: bool = True
    skills: bool = True
    cap_1m: bool = True
    max_decisions: int = 160


METHOD_CONFIG: dict[str, PolicyVariant] = {
    "full": PolicyVariant(name="full"),
    "CWP-only": PolicyVariant(name="CWP-only", policy="cwp", gate=False, skills=False,
                              max_decisions=40),
    "no-gate": PolicyVariant(name="no-gate", gate=False),
    "no-skill": PolicyVariant(name="no-skill", skills=False),
    "no-Jev": PolicyVariant(name="no-Jev", policy="random", gate=False, skills=False,
                            max_decisions=40),
    "geodesic-label": PolicyVariant(name="geodesic-label"),
    "only-SFT": PolicyVariant(name="only-SFT"),
    "no-1m-cap": PolicyVariant(name="no-1m-cap", cap_1m=False),
}


@dataclass
class DecisionRecord:
    """单次决策日志（run_log_full.jsonl 使用）。"""

    episode_id: str
    step: int
    clause_idx: int
    skill: str
    n_peaks: int
    chosen_label: int
    chosen_stop: bool
    label_valid: bool
    fallback: bool
    gate_result: str
    hold: bool
    rejected_stop: bool
    done: bool
    done_prob: float
    option_strings: list[str]
    probs: list[float]
    peak_scores: list[float]
    pose: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        """序列化。"""
        return {
            "episode_id": self.episode_id,
            "step": int(self.step),
            "clause_idx": int(self.clause_idx),
            "skill": self.skill,
            "n_peaks": int(self.n_peaks),
            "chosen_label": int(self.chosen_label),
            "chosen_stop": bool(self.chosen_stop),
            "label_valid": bool(self.label_valid),
            "fallback": bool(self.fallback),
            "gate_result": self.gate_result,
            "hold": bool(self.hold),
            "rejected_stop": bool(self.rejected_stop),
            "done": bool(self.done),
            "done_prob": round(float(self.done_prob), 4),
            "option_strings": self.option_strings,
            "probs": [round(float(v), 5) for v in self.probs],
            "peak_scores": [round(float(v), 4) for v in self.peak_scores],
            "pose": [round(float(v), 3) for v in self.pose],
        }


@dataclass
class EpisodeResult:
    """一条 episode 的评测结果。"""

    episode_id: str
    method: str
    scene_id: int
    success: bool
    spl: float
    ne: float
    os: float
    env_steps: int
    decisions: int
    travelled_m: float
    route_length_m: float
    n_clauses: int
    holds: int
    rejected_stops: int
    fallbacks: int
    collisions: int
    stopped: bool
    lat_cwp_ms: list[float] = field(default_factory=list)
    lat_jev_ms: list[float] = field(default_factory=list)
    lat_gate_ms: list[float] = field(default_factory=list)
    records: list[DecisionRecord] = field(default_factory=list)
    dapo_decisions: list[tuple[np.ndarray, int]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """序列化（不含逐决策记录）。"""
        return {
            "episode_id": self.episode_id,
            "method": self.method,
            "scene_id": int(self.scene_id),
            "success": bool(self.success),
            "spl": round(float(self.spl), 4),
            "ne": round(float(self.ne), 3),
            "os": round(float(self.os), 4),
            "env_steps": int(self.env_steps),
            "decisions": int(self.decisions),
            "travelled_m": round(float(self.travelled_m), 3),
            "route_length_m": round(float(self.route_length_m), 3),
            "n_clauses": int(self.n_clauses),
            "holds": int(self.holds),
            "rejected_stops": int(self.rejected_stops),
            "fallbacks": int(self.fallbacks),
            "collisions": int(self.collisions),
            "stopped": bool(self.stopped),
            "lat_cwp_mean_ms": round(float(np.mean(self.lat_cwp_ms)) if self.lat_cwp_ms else 0.0, 4),
            "lat_jev_mean_ms": round(float(np.mean(self.lat_jev_ms)) if self.lat_jev_ms else 0.0, 4),
        }


def _spl(success: bool, route_geod: float, travelled: float) -> float:
    """R2R-CE 风格 SPL：成功 × 最短路径 / max(最短路径, 实际路程)。"""
    if not success:
        return 0.0
    denom = max(route_geod, travelled, 1e-6)
    return float(min(1.0, route_geod / denom))


def run_episode(
    scene: Scene,
    episode: Episode,
    cfg: Config,
    model: JevLiteModel | None,
    method: str,
    seed: int,
    collect_records: bool = False,
    collect_dapo: bool = False,
) -> EpisodeResult:
    """在一条 episode 上运行指定方法，返回评测结果。"""
    variant = METHOD_CONFIG[method]
    sim = PolarNavSim(scene=scene, cfg=cfg)
    sim.reset(episode.start, episode.goal_xy)
    info = parse_instruction(episode.instruction)
    n_clauses = max(info.n_clauses, 1)
    state = AgentState()
    rng = np.random.default_rng(seed)
    route_geod = max(sim.geodesic_distance(), 1e-6)
    os_flag = 0.0
    stopped = False
    decisions = 0
    holds = 0
    rejected = 0
    fallbacks = 0
    lat_cwp: list[float] = []
    lat_jev: list[float] = []
    lat_gate: list[float] = []
    records: list[DecisionRecord] = []
    dapo_decisions: list[tuple[np.ndarray, int]] = []
    prev_ok = True

    while decisions < variant.max_decisions and sim.env_steps < cfg.executor.max_env_steps:
        if sim.success_at():
            os_flag = 1.0
        t0 = time.perf_counter()
        obs = sim.observe()
        t1 = time.perf_counter()
        peaks, _, pano_d, pano_c = propose_peaks(
            scene, obs.pose[0], obs.pose[1], obs.pose[2], cfg,
            pano=(obs.pano_depth, obs.pano_cls),
            noise_salt=(int(seed) * 2_654_435_761) % 997,
        )
        t2 = time.perf_counter()
        cwp_ms = (t1 - t0 + t2 - t1) * 1000.0
        lat_cwp.append(cwp_ms)
        peak_scores = [float(p.score) for p in peaks]

        # ---------------- CWP-only：最高分峰值贪心 ----------------
        if variant.policy == "cwp":
            decisions += 1
            if not peaks:
                sim.turn_left_lookaround()
                prev_ok = False
                continue
            if max(p.distance for p in peaks) <= 0.8 or decisions >= variant.max_decisions:
                stopped = True
                break
            peak = peaks[0]
            sim.execute(peak.heading_deg, peak.distance, cap_1m=variant.cap_1m)
            continue

        # ---------------- no-Jev：随机合法峰值 ----------------
        if variant.policy == "random":
            decisions += 1
            if not peaks:
                sim.turn_left_lookaround()
                continue
            peak = peaks[int(rng.integers(0, len(peaks)))]
            sim.execute(peak.heading_deg, peak.distance, cap_1m=variant.cap_1m)
            continue

        # ---------------- Jev 闭集决策 ----------------
        if not peaks:
            # 无峰值：左转 30°（两个动作）后重新观测
            sim.turn_left_lookaround()
            state.last_result = 2
            decisions += 1
            prev_ok = False
            continue
        skill = (
            select_skill(
                clause_idx=state.clause_idx,
                n_clauses=n_clauses,
                last_result=state.last_result,
                fail_streak=state.fail_streak,
                fallback_exhausted=state.fallback_exhausted,
                just_rejected_stop=state.just_rejected_stop,
                prev_action_ok=prev_ok,
            )
            if variant.skills
            else "select"
        )
        ctx = make_context(
            info, state, obs, scene.width_m, scene.height_m, skill
        )
        if model is None:
            raise ValueError("Jev 决策需要模型")
        # recover 技能提示下从闭集中屏蔽 stop（避免“被拒 stop → 再次 stop”的死循环；
        # no-skill 变体只有一个通用技能，因而失去该保护，这正是该消融要检验的点）
        allow_stop = skill != "recover"
        choice, done_prob, probs, _, done_vec = predict_pair(
            model, ctx, peaks, cfg, allow_stop=allow_stop
        )
        done = bool(done_prob >= (model.done_threshold if model is not None else 0.5))
        t3 = time.perf_counter()
        jev_ms = (t3 - t2) * 1000.0
        lat_jev.append(jev_ms)
        state.just_rejected_stop = False
        state.fallback_exhausted = False
        state.n_fallback += int(choice.fallback)
        fallbacks += int(choice.fallback)
        decisions += 1

        t_gate0 = time.perf_counter()
        if variant.gate:
            gate = apply_gate_wrapper(state.clause_idx, n_clauses, done, choice.chosen_stop)
        else:
            # 无门控消融：接受任意 stop；done 推进条款但不 hold
            if choice.chosen_stop:
                gate = GateOutcome(result=GATE_ACCEPT_STOP, clause_idx=state.clause_idx,
                                   hold=False, rejected_stop=False, clause_advanced=False,
                                   accepted_stop=True)
            elif done and state.clause_idx < n_clauses - 1:
                gate = GateOutcome(result="advance_no_hold", clause_idx=state.clause_idx + 1,
                                   hold=False, rejected_stop=False, clause_advanced=True,
                                   accepted_stop=False)
            else:
                gate = GateOutcome(result=GATE_ACCEPT, clause_idx=state.clause_idx, hold=False,
                                   rejected_stop=False, clause_advanced=False,
                                   accepted_stop=False)
        lat_gate.append((time.perf_counter() - t_gate0) * 1000.0)

        record = None
        if collect_records:
            record = DecisionRecord(
                episode_id=episode.episode_id,
                step=decisions,
                clause_idx=state.clause_idx,
                skill=skill,
                n_peaks=len(peaks),
                chosen_label=int(choice.chosen_idx),
                chosen_stop=bool(choice.chosen_stop),
                label_valid=not choice.fallback,
                fallback=bool(choice.fallback),
                gate_result=gate.result,
                hold=bool(gate.hold),
                rejected_stop=bool(gate.rejected_stop),
                done=bool(done),
                done_prob=float(done_prob),
                option_strings=option_strings(peaks),
                probs=[float(v) for v in probs],
                peak_scores=peak_scores,
                pose=obs.pose,
            )

        if gate.hold:
            holds += 1
            rejected += int(gate.rejected_stop)
            if gate.clause_advanced:
                state.clause_idx = gate.clause_idx
            state.just_rejected_stop = gate.rejected_stop
            state.n_holds = holds
            state.n_rejected_stop = rejected
            if collect_dapo and record is not None:
                dapo_decisions.append((build_option_matrix(ctx, peaks, cfg), int(choice.chosen_idx)))
            if collect_records and record is not None:
                records.append(record)
            prev_ok = False
            if rejected >= 12:
                # 安全阀：被拒 stop 次数过多时结束本 episode（避免无限 hold）
                break
            continue
        if gate.accepted_stop:
            stopped = True
            if collect_records and record is not None:
                records.append(record)
            break

        if collect_dapo:
            dapo_decisions.append((build_option_matrix(ctx, peaks, cfg), int(choice.chosen_idx)))
        peak = peaks[int(np.clip(choice.chosen_idx, 0, len(peaks) - 1))]
        exec_res = sim.execute(peak.heading_deg, peak.distance, cap_1m=variant.cap_1m)
        state.push_history(peak)
        if exec_res.failed:
            state.last_result = 1 if exec_res.collision else 2
            state.fail_streak += 1
            state.avoid_heading = peak.heading_deg
            prev_ok = False
            if state.fail_streak >= cfg.executor.max_fail_streak:
                # 连续 3 次失败：不调模型，原地左转 90°
                sim.turn_left_no_model()
                state.fail_streak = 0
        else:
            state.last_result = 0
            state.fail_streak = 0
            prev_ok = True
        if sim.success_at():
            os_flag = 1.0
        if collect_records and record is not None:
            records.append(record)

    ne = sim.geodesic_distance()
    success = bool(stopped and ne <= cfg.eval.success_radius)
    spl = _spl(success, route_geod, sim.travelled_m)
    return EpisodeResult(
        episode_id=episode.episode_id,
        method=method,
        scene_id=scene.scene_id,
        success=success,
        spl=spl,
        ne=ne,
        os=os_flag,
        env_steps=int(sim.env_steps),
        decisions=int(decisions),
        travelled_m=float(sim.travelled_m),
        route_length_m=float(route_geod),
        n_clauses=int(n_clauses),
        holds=int(holds),
        rejected_stops=int(rejected),
        fallbacks=int(fallbacks),
        collisions=int(sim.collisions),
        stopped=bool(stopped),
        lat_cwp_ms=lat_cwp,
        lat_jev_ms=lat_jev,
        lat_gate_ms=lat_gate,
        records=records,
        dapo_decisions=dapo_decisions,
    )


def apply_gate_wrapper(clause_idx: int, n_clauses: int, done: bool, chosen_stop: bool) -> GateOutcome:
    """导入包装（保持 policies 中接口清晰，便于自检 monkeypatch）。"""
    from .gate import apply_gate

    return apply_gate(clause_idx, n_clauses, done, chosen_stop)


def rollout_group(
    scenes: dict[int, Scene],
    episodes: list[Episode],
    cfg: Config,
    model: JevLiteModel,
    round_idx: int,
    group_size: int | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """DAPO 采样：对同一条 episode 采样 ``group_size`` 条轨迹（组内相对优势）。

    Returns:
        每条轨迹 ``{"episode_id", "reward", "success", "spl", "decisions": [(opt_mat, idx), ...]}``。
    """
    from .train_loop import Rollout, RolloutDecision

    jc = cfg.jev
    g = group_size if group_size is not None else jc.dapo_group
    base_seed = cfg.seed if seed is None else seed
    ep = episodes[(round_idx - 1) % max(len(episodes), 1)]
    scene = scenes[ep.scene_id]
    rollouts: list[Rollout] = []
    for k in range(g):
        result = run_episode(
            scene, ep, cfg, model, "full",
            seed=base_seed + round_idx * 7919 + k * 104729,
            collect_dapo=True,
        )
        efficiency = min(1.0, result.route_length_m / max(result.travelled_m, 1e-6)) if result.success else 0.0
        reward = (
            jc.reward_success * float(result.success)
            + jc.reward_spl * result.spl
            + jc.reward_eff * efficiency
        )
        decisions = [RolloutDecision(opt_mat=m, chosen_idx=i) for m, i in result.dapo_decisions]
        rollouts.append(
            Rollout(decisions=decisions, reward=reward, success=result.success, spl=result.spl)
        )
    return rollouts
