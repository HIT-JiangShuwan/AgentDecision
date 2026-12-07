"""结构化闭集决策器（Jev-Lite）：选项特征、闭集 softmax、两问联合打分与非法标签回退。

接口与现有技术文献中的 Jev 一致，只是把 4B 多模态骨干替换为**可学习的结构化打分器**：

* 状态：当前条款词袋（哈希 64 维）、剩余条款数、条款位置、最近 4 次选择、避开方位、
  上一动作结果 one-hot、位姿归一化、前视 RGB-D 16 维特征、技能 one-hot；
* 选项：每个 CWP 峰值一个选项（≤5 个）+ 单独的 stop 选项；选项特征含距离、方位
  sin/cos、前向/左向偏移、CWP 分数、来源视角 one-hot、方位词×方位、地标词×距离/方位、
  候选方向窗口内的地标可见性等；选项按原 CWP 索引顺序排列（顺序不随分数漂移）；
* 两问共享状态、一次前向：问题一“当前条款是否完成”（continue/done 二分类），
  问题二“下一个路点”（闭集 softmax），两问都只做线性打分；
* 非法输出处理：若解码结果不在可选项集合内，用同一候选列表重投一次（置“上次非法”
  特征），仍失败则回退到最高 CWP 分峰值并标记 fallback；全程不重算热图；
* 参数量 ≤3000（打印参数量）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config, JevCfg
from .cwp import Peak, direction_sight, landmark_sight
from .env import Observation
from .skills import (
    DIRECTION_WORDS,
    SKILL_NAMES,
    InstructionInfo,
    current_clause_class,
    current_direction_idx,
    parse_instruction,
    skill_index,
)

#: 选项特征维度（见 :func:`build_option_matrix` 中的逐段说明）
OPTION_FEATURE_DIM: int = 102
#: 两问之一“条款是否完成”的特征维度
DONE_FEATURE_DIM: int = 32
#: 状态向量维度（哈希 64 + 条款/历史/位姿/前视/技能等）
STATE_DIM: int = 129
#: stop 交互特征在选项特征中的起始位置（末尾 7 个：6 个交互 + 1 个偏置）
STOP_BLOCK_START: int = OPTION_FEATURE_DIM - 7


def _onehot(idx: int, n: int) -> np.ndarray:
    """one-hot 向量。"""
    vec = np.zeros(n, dtype=np.float32)
    if 0 <= idx < n:
        vec[idx] = 1.0
    return vec


@dataclass
class AgentState:
    """运行期的智能体状态（不包含任何真值坐标）。"""

    clause_idx: int = 0
    history: list[dict[str, float]] = field(default_factory=list)  # 最近选择摘要
    last_result: int = 0  # 0=成功 1=碰撞 2=停滞
    fail_streak: int = 0
    avoid_heading: float | None = None  # 需要避开的方位（相对机体，度）
    n_holds: int = 0
    n_rejected_stop: int = 0
    n_fallback: int = 0
    just_rejected_stop: bool = False
    fallback_exhausted: bool = False

    def push_history(self, peak: Peak | None) -> None:
        """记录最近一次选择摘要（最多保留 4 条）。"""
        if peak is None:
            entry = {"distance": 0.0, "cos": 0.0, "sin": 0.0, "view_idx": -1.0}
        else:
            entry = {
                "distance": float(peak.distance),
                "cos": float(np.cos(np.radians(peak.heading_deg))),
                "sin": float(np.sin(np.radians(peak.heading_deg))),
                "view_idx": float(peak.view_idx),
            }
        self.history.append(entry)
        if len(self.history) > 4:
            self.history = self.history[-4:]


@dataclass
class DecisionContext:
    """一次决策所需的全部输入（状态 + 观测 + 指令 + 技能）。"""

    instruction: InstructionInfo
    state: AgentState
    pose: tuple[float, float, float]
    front_feat: np.ndarray
    pano_depth: np.ndarray
    pano_cls: np.ndarray
    scene_w: float
    scene_h: float
    skill: str
    visible: np.ndarray = field(default_factory=lambda: np.zeros(8, dtype=np.float32))
    min_dist: np.ndarray = field(default_factory=lambda: np.full(8, 99.0, dtype=np.float32))
    min_rel: np.ndarray = field(default_factory=lambda: np.zeros(8, dtype=np.float32))
    # 供附图/日志
    clause_text: str = ""
    # 最近一次非法标签标记（重投时使用）
    invalid_retry: bool = False


def make_context(
    instruction: InstructionInfo,
    state: AgentState,
    obs: Observation,
    scene_w: float,
    scene_h: float,
    skill: str,
) -> DecisionContext:
    """由观测与状态构造决策上下文（含 360° 地标可见性统计）。"""
    vis, dist, rel = landmark_sight(obs.pano_depth, obs.pano_cls, n_landmarks=8)
    clause_text = ""
    if instruction.clauses:
        idx = min(max(state.clause_idx, 0), len(instruction.clauses) - 1)
        clause_text = instruction.clauses[idx].text
    return DecisionContext(
        instruction=instruction,
        state=state,
        pose=obs.pose,
        front_feat=obs.front_feat,
        pano_depth=obs.pano_depth,
        pano_cls=obs.pano_cls,
        scene_w=scene_w,
        scene_h=scene_h,
        skill=skill,
        visible=vis,
        min_dist=dist,
        min_rel=rel,
        clause_text=clause_text,
    )


def option_feature_dim(cfg: Config | None = None) -> int:
    """选项特征维度。"""
    return OPTION_FEATURE_DIM


def done_feature_dim(cfg: Config | None = None) -> int:
    """条款完成二分类特征维度。"""
    return DONE_FEATURE_DIM


def build_state_vector(ctx: DecisionContext) -> np.ndarray:
    """构造状态向量（含当前条款的哈希词袋）。"""
    f = np.zeros(STATE_DIM, dtype=np.float32)
    info = ctx.instruction
    n = max(info.n_clauses, 1)
    # [0:64] 当前条款字符 bigram 哈希词袋
    text = ctx.clause_text
    counts = np.zeros(64, dtype=np.float32)
    for i in range(len(text) - 1):
        key = (ord(text[i]) * 131 + ord(text[i + 1])) % 64
        counts[key] += 1.0
    if counts.sum() > 0:
        counts /= counts.sum()
    f[0:64] = counts
    f[64] = ctx.state.clause_idx / n
    f[65] = max(0, n - 1 - ctx.state.clause_idx) / n
    cur_cls = current_clause_class(info, ctx.state.clause_idx)
    goal_cls = info.goal_class
    f[66:74] = _onehot(cur_cls, 8)
    f[74:82] = _onehot(goal_cls, 8)
    dir_idx = current_direction_idx(info, ctx.state.clause_idx)
    f[82:88] = _onehot(dir_idx, 6)
    f[88:100] = _history_block(ctx.state)
    f[100] = ctx.pose[0] / max(ctx.scene_w, 1e-3)
    f[101] = ctx.pose[1] / max(ctx.scene_h, 1e-3)
    f[102] = float(np.sin(ctx.pose[2]))
    f[103] = float(np.cos(ctx.pose[2]))
    f[104:120] = np.asarray(ctx.front_feat, dtype=np.float32)[:16]
    f[120:123] = _onehot(skill_index(ctx.skill), 3)
    f[123:126] = _onehot(int(ctx.state.last_result), 3)
    if ctx.state.avoid_heading is not None:
        f[126] = float(np.cos(np.radians(ctx.state.avoid_heading)))
        f[127] = float(np.sin(np.radians(ctx.state.avoid_heading)))
    f[128] = min(ctx.state.fail_streak, 3) / 3.0
    return f


def _history_block(state: AgentState) -> np.ndarray:
    """最近 4 次选择摘要（距离/方位 cos/方位 sin）。"""
    block = np.zeros(12, dtype=np.float32)
    hist = state.history[-4:]
    for i, entry in enumerate(hist):
        base = i * 3
        block[base + 0] = float(entry.get("distance", 0.0)) / 3.0
        block[base + 1] = float(entry.get("cos", 0.0))
        block[base + 2] = float(entry.get("sin", 0.0))
    return block


def build_option_matrix(ctx: DecisionContext, peaks: list[Peak], cfg: Config) -> np.ndarray:
    """构造闭集选项特征矩阵：``(len(peaks)+1, OPTION_FEATURE_DIM)``，最后一行为 stop。

    逐段说明（92 维常规特征 + 6 维 stop 交互 + 1 维偏置）::

        0      距离/3.0
        1,2    方位 sin/cos
        3,4    前向、左向偏移/3.0
        5      CWP 分数
        6:18   来源视角 one-hot(12)
        18:30  方位词 one-hot(6) × 方位 cos/sin
        30:36  方位词 one-hot(6) × 距离/3.0
        36:52  当前条款地标 one-hot(8) × [方位 cos, 距离/3.0]
        52:68  末条款地标 one-hot(8) × [方位 cos, 距离/3.0]
        68:76  候选方向窗口内 8 类地标的可见标志
        76:84  候选方向窗口内 8 类地标的最近距离/3.5
        84:88  [当前地标可见, 距离, 目标地标可见, 距离]
        88:91  技能 one-hot(3)
        91:95  与避开方位/上次选择方位的点积特征
        95:101 stop 交互（仅 stop 行非零）
        101    偏置
    """
    jc = cfg.jev
    info = ctx.instruction
    state = ctx.state
    cur_cls = current_clause_class(info, state.clause_idx)
    goal_cls = info.goal_class
    cur_idx = cur_cls - 2 if cur_cls >= 2 else -1
    goal_idx = goal_cls - 2 if goal_cls >= 2 else -1
    dir_idx = current_direction_idx(info, state.clause_idx)
    skill_oh = _onehot(skill_index(ctx.skill), 3)
    avoid = state.avoid_heading
    last_heading = None
    if state.history:
        h = state.history[-1]
        last_heading = float(np.degrees(np.arctan2(h["sin"], h["cos"])))
    mat = np.zeros((len(peaks) + 1, OPTION_FEATURE_DIM), dtype=np.float32)
    for i, peak in enumerate(peaks):
        rel = peak.heading_deg
        cos_r = float(np.cos(np.radians(rel)))
        sin_r = float(np.sin(np.radians(rel)))
        vis, dist = direction_sight(
            ctx.pano_depth, ctx.pano_cls, rel, jc.ground_window_deg, n_landmarks=8
        )
        f = mat[i]
        f[0] = peak.distance / 3.0
        f[1] = sin_r
        f[2] = cos_r
        f[3] = peak.fwd / 3.0
        f[4] = peak.left / 3.0
        f[5] = peak.score
        f[6:18] = _onehot(peak.view_idx, 12)
        for k in range(6):
            is_dir = 1.0 if dir_idx == k else 0.0
            f[18 + 2 * k] = is_dir * cos_r
            f[19 + 2 * k] = is_dir * sin_r
        f[30:36] = _onehot(dir_idx, 6) * (peak.distance / 3.0)
        for c in range(8):
            is_cur = 1.0 if cur_idx == c else 0.0
            is_goal = 1.0 if goal_idx == c else 0.0
            f[36 + 2 * c] = is_cur * cos_r
            f[37 + 2 * c] = is_cur * (peak.distance / 3.0)
            f[52 + 2 * c] = is_goal * cos_r
            f[53 + 2 * c] = is_goal * (peak.distance / 3.0)
        f[68:76] = vis
        for c in range(8):
            f[76 + c] = float(dist[c]) / 3.5 if vis[c] > 0 else 0.0
        f[84] = float(vis[cur_idx]) if 0 <= cur_idx < 8 else 0.0
        f[85] = float(dist[cur_idx]) / 3.5 if (0 <= cur_idx < 8 and vis[cur_idx] > 0) else 0.0
        f[86] = float(vis[goal_idx]) if 0 <= goal_idx < 8 else 0.0
        f[87] = float(dist[goal_idx]) / 3.5 if (0 <= goal_idx < 8 and vis[goal_idx] > 0) else 0.0
        f[88:91] = skill_oh
        if avoid is not None:
            f[91] = float(np.cos(np.radians(rel - avoid)))
            f[92] = float(np.sin(np.radians(rel - avoid)))
        if last_heading is not None:
            f[93] = float(np.cos(np.radians(rel - last_heading)))
            f[94] = float(np.sin(np.radians(rel - last_heading)))
        f[OPTION_FEATURE_DIM - 1] = 1.0
    # ---- stop 选项 ----
    stop_row = mat[len(peaks)]
    stop_row[84] = float(ctx.visible[cur_idx]) if 0 <= cur_idx < 8 else 0.0
    stop_row[85] = float(ctx.min_dist[cur_idx]) / 3.5 if (
        0 <= cur_idx < 8 and ctx.visible[cur_idx] > 0
    ) else 0.0
    stop_row[86] = float(ctx.visible[goal_idx]) if 0 <= goal_idx < 8 else 0.0
    stop_row[87] = float(ctx.min_dist[goal_idx]) / 3.5 if (
        0 <= goal_idx < 8 and ctx.visible[goal_idx] > 0
    ) else 0.0
    stop_row[88:91] = skill_oh
    stop_row[STOP_BLOCK_START] = 1.0  # stop_flag
    stop_row[STOP_BLOCK_START + 1] = stop_row[86]  # stop × 目标地标可见
    stop_row[STOP_BLOCK_START + 2] = (1.0 - stop_row[87]) if stop_row[86] > 0.5 else 0.0
    stop_row[STOP_BLOCK_START + 3] = stop_row[84]  # stop × 当前地标可见
    stop_row[STOP_BLOCK_START + 4] = (1.0 - stop_row[85]) if stop_row[84] > 0.5 else 0.0
    is_last = 1.0 if state.clause_idx >= len(info.clauses) - 1 else 0.0
    stop_row[STOP_BLOCK_START + 5] = is_last  # stop × 末条款指示
    stop_row[OPTION_FEATURE_DIM - 1] = 1.0
    return mat


def build_done_vector(ctx: DecisionContext, peaks: list[Peak]) -> np.ndarray:
    """构造“当前条款是否完成”的二分类特征。"""
    f = np.zeros(DONE_FEATURE_DIM, dtype=np.float32)
    info = ctx.instruction
    state = ctx.state
    n = max(info.n_clauses, 1)
    cur_cls = current_clause_class(info, state.clause_idx)
    goal_cls = info.goal_class
    cur_idx = cur_cls - 2 if cur_cls >= 2 else -1
    goal_idx = goal_cls - 2 if goal_cls >= 2 else -1
    f[0] = float(ctx.visible[cur_idx]) if 0 <= cur_idx < 8 else 0.0
    f[1] = float(ctx.min_dist[cur_idx]) / 3.5 if (0 <= cur_idx < 8 and f[0] > 0) else 0.0
    f[2] = float(ctx.visible[goal_idx]) if 0 <= goal_idx < 8 else 0.0
    f[3] = float(ctx.min_dist[goal_idx]) / 3.5 if (0 <= goal_idx < 8 and f[2] > 0) else 0.0
    f[4] = state.clause_idx / n
    f[5] = max(0, n - 1 - state.clause_idx) / n
    f[6:9] = _onehot(int(state.last_result), 3)
    f[9] = min(state.fail_streak, 3) / 3.0
    front = ctx.front_feat[:4] if ctx.front_feat.size >= 4 else np.zeros(4)
    f[10] = float(np.mean(front))
    visible_any = ctx.visible > 0.5
    if visible_any.any():
        f[11] = float(np.min(ctx.min_dist[visible_any])) / 3.5
        f[12] = float(visible_any.sum()) / 8.0
    else:
        f[11] = 1.0  # 没有可见地标时距离归一化置最大
        f[12] = 0.0
    f[13:19] = _onehot(current_direction_idx(info, state.clause_idx), 6)
    f[19:22] = _onehot(skill_index(ctx.skill), 3)
    f[22] = min(state.n_holds, 5) / 5.0
    f[23] = 1.0 if state.just_rejected_stop else 0.0
    f[24] = 1.0 if state.fallback_exhausted else 0.0
    # 可见性 × 条款位置/距离 交互项：避免“可见但很远”或“末条款”导致的误判
    cf = state.clause_idx / n
    f[25] = f[0] * f[1]
    f[26] = f[0] * (1.0 - f[1])
    f[27] = f[2] * f[3]
    f[28] = f[2] * (1.0 - f[3])
    f[29] = (1.0 - cf) * f[0]
    f[30] = cf * f[2]
    f[31] = cf * (1.0 - f[3])
    return f


def option_strings(peaks: list[Peak]) -> list[str]:
    """闭集选项的文本表示（附图 3 / 决策日志使用）。"""
    out = [
        f"d={p.distance:.2f}m, h={p.heading_deg:+.0f}°, fwd={p.fwd:.2f}, "
        f"left={p.left:.2f}, s={p.score:.2f}, v={p.view_idx}"
        for p in peaks
    ]
    out.append("stop")
    return out


def softmax(x: np.ndarray) -> np.ndarray:
    """数值稳定的 softmax。"""
    if x.size == 0:
        return x
    z = x - np.max(x)
    e = np.exp(z)
    return e / (np.sum(e) + 1e-12)


def sigmoid(x: float) -> float:
    """数值稳定的 sigmoid。"""
    if x >= 0:
        return 1.0 / (1.0 + np.exp(-x))
    z = np.exp(x)
    return float(z / (1.0 + z))


@dataclass
class JevLiteModel:
    """Jev-Lite 线性打分模型（选项打分器 + 条款完成二分类器）。"""

    w_opt: np.ndarray
    w_done: np.ndarray
    done_threshold: float = 0.5

    @property
    def n_params(self) -> int:
        """参数量。"""
        return int(self.w_opt.size + self.w_done.size)

    def option_probs(self, opt_mat: np.ndarray) -> np.ndarray:
        """闭集 softmax（一次前向同时得到全部选项概率）。"""
        return softmax(opt_mat @ self.w_opt)

    def option_scores(self, opt_mat: np.ndarray) -> np.ndarray:
        """选项原始打分。"""
        return opt_mat @ self.w_opt

    def done_prob(self, done_vec: np.ndarray) -> float:
        """当前条款完成概率。"""
        return sigmoid(float(done_vec @ self.w_done))

    def to_dict(self) -> dict[str, Any]:
        """序列化为可保存字典。"""
        return {
            "w_opt": self.w_opt.tolist(),
            "w_done": self.w_done.tolist(),
            "done_threshold": float(self.done_threshold),
            "n_params": self.n_params,
        }

    def save(self, path: str | Path) -> None:
        """保存为 ``.npz``。"""
        np.savez(path, w_opt=self.w_opt, w_done=self.w_done,
                 done_threshold=np.asarray(self.done_threshold))

    @staticmethod
    def load(path: str | Path) -> "JevLiteModel":
        """从 ``.npz`` 加载。"""
        data = np.load(path)
        thr = float(data["done_threshold"]) if "done_threshold" in data else 0.5
        return JevLiteModel(
            w_opt=np.asarray(data["w_opt"], dtype=np.float64),
            w_done=np.asarray(data["w_done"], dtype=np.float64),
            done_threshold=thr,
        )


@dataclass
class ChoiceResult:
    """一次闭集解码结果。"""

    chosen_idx: int
    chosen_stop: bool
    probs: np.ndarray
    fallback: bool
    invalid_attempts: int


def choose_with_fallback(
    model: JevLiteModel,
    opt_mat: np.ndarray,
    peaks: list[Peak],
    invalid_retry: bool = False,
    allow_stop: bool = True,
) -> ChoiceResult:
    """闭集解码 + 非法输出处理（重投一次 → 回退最高分峰值）。

    ``allow_stop=False`` 时把 stop 选项从闭集中屏蔽（recover 技能下不允许原地停止）。
    正常路径下 softmax 的 argmax 一定在闭集内；本函数仍保留防御性处理：
    若特征/权重出现 NaN 或概率退化，则重投一次（``invalid_retry=True``，不重算热图），
    仍失败则回退到热图最高分峰值并标记 ``fallback=True``。
    """
    n_opt = len(peaks) + 1
    scores = model.option_scores(opt_mat)
    if not allow_stop and scores.size > 1:
        scores = scores.copy()
        scores[-1] = -1e9
    probs = softmax(scores)
    invalid_attempts = 0
    ok = np.all(np.isfinite(probs)) and probs.size == n_opt and probs.sum() > 1e-9
    if not ok:
        invalid_attempts = 1
        # 重投：加“上次标签非法”特征（对全部选项同一偏置，仅作模拟）
        retry = opt_mat.copy()
        retry[:, -1] += 1.0 if invalid_retry else 0.0
        probs = softmax(retry @ model.w_opt)
        if not allow_stop and probs.size > 1:
            probs = probs.copy()
            probs[-1] = 0.0
            probs = probs / (probs.sum() + 1e-12)
        ok = np.all(np.isfinite(probs)) and probs.size == n_opt and probs.sum() > 1e-9
    if not ok:
        fallback_idx = int(np.argmax([p.score for p in peaks])) if peaks else 0
        return ChoiceResult(
            chosen_idx=fallback_idx,
            chosen_stop=(fallback_idx >= len(peaks)),
            probs=np.ones(n_opt, dtype=np.float64) / max(n_opt, 1),
            fallback=True,
            invalid_attempts=max(invalid_attempts, 1),
        )
    idx = int(np.argmax(probs))
    return ChoiceResult(
        chosen_idx=idx,
        chosen_stop=(idx >= len(peaks)),
        probs=probs,
        fallback=False,
        invalid_attempts=invalid_attempts,
    )


def predict_pair(
    model: JevLiteModel,
    ctx: DecisionContext,
    peaks: list[Peak],
    cfg: Config,
    allow_stop: bool = True,
) -> tuple[ChoiceResult, float, np.ndarray, np.ndarray, np.ndarray]:
    """一次前向同时回答两问。

    Returns:
        ``(choice, done_prob, option_probs, option_probs, done_vec)``。
    """
    opt_mat = build_option_matrix(ctx, peaks, cfg)
    done_vec = build_done_vector(ctx, peaks)
    choice = choose_with_fallback(model, opt_mat, peaks, allow_stop=allow_stop)
    done_prob = model.done_prob(done_vec)
    return choice, done_prob, choice.probs, choice.probs, done_vec
