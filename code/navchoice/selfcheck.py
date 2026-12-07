"""自检：几何 / 渲染一致性 / CWP 热图与 NMS / 执行器 / 门控 / A* / 指标 / 可复现性。

运行::

    python -m navchoice.selfcheck

全部断言通过时返回 0；任一断言失败抛出 ``AssertionError`` 并返回非零退出码。
自检不依赖任何已生成的实验数据文件（自制小场景即可），可与 ``run_all.py`` 独立运行。
"""

from __future__ import annotations

import sys
from dataclasses import replace
from typing import Any

import numpy as np

from .astar import astar_label
from .config import CwpCfg, default_config
from .cwp import _local_maxima, coverage_diagnostic, nms_peaks, propose_peaks
from .episodes import sample_episode
from .executor import execute_peak, move_forward, turn_toward
from .gate import (
    GATE_ACCEPT,
    GATE_ACCEPT_STOP,
    GATE_HOLD_ADVANCE,
    GATE_REJECTED_STOP_HOLD,
    apply_gate,
)
from .geometry import (
    body_to_world,
    bfs_geodesic,
    dist_bin_center,
    dist_bin_index,
    heading_bin_index,
    wrap_deg,
    world_to_cell,
)
from .jev import (
    DONE_FEATURE_DIM,
    OPTION_FEATURE_DIM,
    STATE_DIM,
    AgentState,
    JevLiteModel,
    build_option_matrix,
    build_state_vector,
    make_context,
    softmax,
)
from .metrics import gate_statistics, latency_stats, summarize_results
from .policies import run_episode
from .render import front_rgb_feature, panorama, render_views
from .scenes import build_all_scenes
from .skills import parse_instruction, select_skill

_N_CHECK = 0


def check(cond: bool, msg: str) -> None:
    """断言并计数。"""
    global _N_CHECK
    _N_CHECK += 1
    if not cond:
        raise AssertionError(f"[selfcheck] 第 {_N_CHECK} 项失败：{msg}")
    print(f"  [{_N_CHECK:02d}] {msg}")


def _small_scene():
    """取一个标准场景并返回其走廊起点位姿（自检用）。"""
    cfg = default_config()
    scenes = build_all_scenes(cfg)
    scene = scenes[0]
    x, y = scene.spawn_cells[scene.spawn_cells.shape[0] // 2]
    return cfg, scene, (float(x), float(y), 0.0)


def check_geometry() -> None:
    """极坐标分箱边界、位姿变换与全景映射。"""
    print("几何与分箱")
    cfg = default_config()
    check(abs(wrap_deg(181.0) + 179.0) < 1e-9, "wrap_deg(181°)=-179°")
    check(int(heading_bin_index(-180.0, cfg.cwp)) == 0, "方位 -180° 落在 bin 0")
    check(int(heading_bin_index(179.9, cfg.cwp)) == cfg.cwp.n_az_bins - 1,
          "方位 +179.9° 落在最后一个 bin")
    check(int(dist_bin_index(0.25, cfg.cwp)) == 0, "距离 0.25 m 落在 bin 0")
    check(int(dist_bin_index(3.0, cfg.cwp)) == 11, "距离 3.0 m 落在 bin 11")
    check(abs(dist_bin_center(11, cfg.cwp) - 3.0) < 1e-9, "bin 11 中心距离 = 3.0 m")
    fx, fy = body_to_world(1.0, 2.0, np.radians(90.0), 1.0, 0.0)
    check(abs(fx - 1.0) < 1e-6 and abs(fy - 3.0) < 1e-6, "前向 1 m（朝北）到世界坐标 (+0,+1)")
    lx, ly = body_to_world(1.0, 2.0, 0.0, 0.0, 1.0)
    check(abs(lx - 1.0) < 1e-6 and abs(ly - 3.0) < 1e-6, "左向 1 m（朝东）到世界坐标 (+0,+1)")


def check_render() -> None:
    """12 视角渲染尺寸、形状与 16 维前视特征一致性。"""
    print("渲染")
    cfg, scene, pose = _small_scene()
    rgb, depth = render_views(scene, pose[0], pose[1], pose[2], cfg.render)
    check(rgb.shape == (12, 224, 224, 3) and rgb.dtype == np.uint8,
          "RGB 形状 (12,224,224,3) uint8")
    check(depth.shape == (12, 256, 256) and float(depth.max()) <= cfg.render.depth_norm + 1e-6,
          "深度形状 (12,256,256) 且 ≤3.5 m")
    pano_d, pano_c = panorama(scene, pose[0], pose[1], pose[2], cfg.render)
    feat = front_rgb_feature(pano_d, pano_c, cfg.render)
    check(feat.shape == (16,), "前视特征 16 维")
    front = rgb[0].astype(np.float32) / 255.0
    cols = np.array_split(np.arange(224), 4)
    for g, cc in enumerate(cols):
        mean_col = front[:, cc].mean(axis=(0, 1))
        check(np.allclose(mean_col, feat[g * 4 + 1: g * 4 + 4], atol=0.02),
              f"前视特征第 {g + 1} 组颜色统计与 RGB 渲染一致")
    check(float(np.mean(feat[0::4])) > 0.0, "前视深度统计有效")


def check_cwp() -> None:
    """热图尺寸、NMS 抑制半径、峰值字段与坐标换算。"""
    print("CWP / NMS / 峰值")
    cfg, scene, pose = _small_scene()
    peaks, heat, pano_d, pano_c = propose_peaks(
        scene, pose[0], pose[1], pose[2], cfg,
        pano=panorama(scene, pose[0], pose[1], pose[2], cfg.render),
    )
    check(heat.shape == (120, 12), "热图形状 (120,12)")
    check(0.0 <= float(heat.min()) and float(heat.max()) <= 1.0, "热图取值在 [0,1]")
    check(1 <= len(peaks) <= cfg.cwp.max_peaks, "NMS 保留 1~5 个峰值")
    required = {"idx", "distance", "heading_deg", "fwd", "left", "score", "view_idx",
                "az_bin", "dist_bin", "world_x", "world_y"}
    check(required.issubset(peaks[0].to_dict().keys()), "峰值字段包含七元组与分箱信息")
    for p in peaks:
        check(cfg.cwp.min_dist - 1e-9 <= p.distance <= cfg.cwp.max_dist + 1e-9,
              f"峰值距离 {p.distance:.2f} m 在 0.25~3.0 m")
        wx, wy = body_to_world(pose[0], pose[1], pose[2], p.fwd, p.left)
        check(abs(wx - p.world_xy[0]) < 1e-6 and abs(wy - p.world_xy[1]) < 1e-6,
              "峰值 (fwd,left) 与峰值世界坐标换算一致")
    # 手工构造热图：同一距离上相隔 1 个 bin 的两个局部极大应被抑制为一个
    H = np.zeros((120, 12), dtype=np.float32)
    H[60, 5] = 0.9
    H[61, 5] = 0.8
    H[90, 9] = 0.7
    peaks2 = nms_peaks(H, pose[0], pose[1], pose[2], cfg, scene=scene)
    check(len(peaks2) == 2, "NMS 抑制 6° 内的相邻方位峰（2 个局部极大 -> 2 个保留）")
    check(int(np.sum(_local_maxima(H) & (H >= cfg.cwp.score_thresh))) <= 3,
          "3×3 局部极大检测结果合理")
    # 探针变体覆盖诊断（5 个位姿）运行正常
    poses = np.asarray([[pose[0], pose[1], pose[2]]] * 5)
    refs = np.asarray([[pose[0] + 2.0, pose[1]]] * 5)
    cov = coverage_diagnostic(scene, poses, refs, cfg, "official")
    check(0.0 <= float(cov["coverage_rate"]) <= 1.0, "覆盖诊断覆盖率在 [0,1]")


def check_executor() -> None:
    """1 m 限幅、碰撞丢弃、失败判定与转向截断。"""
    print("执行器")
    cfg, scene, pose = _small_scene()
    res = execute_peak(scene, pose, 0.0, 3.0, cfg, cap_1m=True)
    check(res.n_fwd <= cfg.executor.max_fwd_steps, "1 m 上限：单次前进 ≤4 步（≤1 m）")
    check(abs(res.moved_m - res.n_fwd * 0.25) < 1e-9, "实际位移 = 前进步数 × 0.25 m")
    turned, n_turn = turn_toward(scene, pose, 200.0, cfg)
    check(abs(n_turn) <= 12, "转向动作数截断到半圈（12 个 15° 动作）")
    # 自制小场景：正前方 0.5 m 处是墙，应发生碰撞并丢弃剩余前进
    occ = np.zeros((20, 20), dtype=bool)
    occ[:, 8] = True
    from .scenes import Scene

    tiny = Scene(
        scene_id=999, split="debug", seed=0, res=0.1, width_m=2.0, height_m=2.0,
        occ=occ, sem=np.where(occ, 1, 0).astype(np.int8), rooms=[], landmarks=[],
        corridor_rect=(0.0, 0.0, 2.0, 2.0), corridor_center_y=1.0,
        spawn_cells=np.asarray([[0.3, 1.0]]), free_cells=np.asarray([[0.3, 1.0]]),
    )
    blocked = execute_peak(tiny, (0.3, 1.0, 0.0), 0.0, 1.0, cfg, cap_1m=True)
    check(blocked.collision and blocked.failed, "碰撞被检测并记为失败")
    check(blocked.moved_m < 1.0, "碰撞后丢弃剩余前进（实际位移小于意图位移）")
    _, n_fwd, collision, moved = move_forward(tiny, (0.3, 1.0, 0.0), 1.0, cfg, cap_1m=True)
    check(collision and moved <= 0.5 + 1e-9, "碰撞点之前的自由距离已执行")


def check_gate() -> None:
    """门控四种情形。"""
    print("条款门控")
    g = apply_gate(clause_idx=0, n_clauses=3, done=True, chosen_stop=False)
    check(g.result == GATE_HOLD_ADVANCE and g.hold and g.clause_idx == 1,
          "非末条款 done -> 条款推进 + hold")
    g = apply_gate(clause_idx=0, n_clauses=3, done=False, chosen_stop=True)
    check(g.result == GATE_HOLD_ADVANCE and g.hold,
          "非末条款选择 stop -> 条款推进 + hold")
    g = apply_gate(clause_idx=2, n_clauses=3, done=False, chosen_stop=True)
    check(g.result == GATE_REJECTED_STOP_HOLD and g.hold and g.rejected_stop,
          "末条款 stop 但未完成 -> rejected-stop + hold")
    g = apply_gate(clause_idx=2, n_clauses=3, done=True, chosen_stop=True)
    check(g.result == GATE_ACCEPT_STOP and not g.hold and g.accepted_stop,
          "末条款 stop 且完成 -> 接受停止")
    g = apply_gate(clause_idx=1, n_clauses=3, done=False, chosen_stop=False)
    check(g.result == GATE_ACCEPT and not g.hold, "正常路点 -> 接受执行")


def check_skills() -> None:
    """技能三选一规则与指令解析。"""
    print("技能与指令解析")
    check(select_skill(0, 3, 0, 0, False, False, True) == "select", "进度正常且非末条款 -> select")
    check(select_skill(0, 3, 1, 0, False, False, True) == "recover", "碰撞后 -> recover")
    check(select_skill(2, 3, 0, 0, False, False, True) == "stop-check",
          "末条款且上一步成功 -> stop-check")
    check(select_skill(2, 3, 0, 0, False, True, True) == "recover", "被拒 stop 后 -> recover")
    cfg, scene, _ = _small_scene()
    eps = sample_episode(scene, 0, np.random.default_rng(cfg.seed), cfg, "debug")
    if eps is not None:
        info = parse_instruction(eps.instruction)
        check(info.n_clauses >= 1 and info.goal_class >= 2, "指令解析出条款数与末条款地标")
        check(len(info.text) <= cfg.episode.instruction_chars, "指令长度 ≤280 字符")


def check_astar() -> None:
    """A* 峰值图标注：不调用 Jev、扩展次数与路径可执行性。"""
    print("A* 标注")
    cfg, scene, start = _small_scene()
    from . import jev

    calls = {"n": 0}
    original_predict = jev.predict_pair

    def _counting_predict(*args: Any, **kwargs: Any):
        calls["n"] += 1
        return original_predict(*args, **kwargs)

    jev.predict_pair = _counting_predict  # type: ignore[assignment]
    try:
        rng = np.random.default_rng(cfg.seed + 3)
        result = None
        for ep_idx in range(3):
            ep = sample_episode(scene, ep_idx, rng, cfg, "debug")
            if ep is None:
                continue
            result = astar_label(scene, ep.start, ep.goal_xy, cfg)
            if result.valid:
                break
        check(result is not None and result.expansions > 0, "A* 搜索完成且有扩展节点")
        check(result is not None and result.expansions <= cfg.astar.max_expansions,
              f"A* 扩展次数 ≤{cfg.astar.max_expansions}")
        check(calls["n"] == 0, "A* 搜索过程没有调用 Jev")
        if result is not None and result.valid:
            check(result.reached_goal_band and result.n_hops >= 1,
                  "A* 选中路径进入目标带且 hop 数 ≥1")
            check(result.final_ne_m <= cfg.astar.goal_band_m + 1e-6,
                  "A* 终点在 1.5 m 目标带内")
    finally:
        jev.predict_pair = original_predict  # type: ignore[assignment]


def check_metrics() -> None:
    """指标与手算一致。"""
    print("指标")
    fake = [
        {"success": True, "spl": 0.5, "ne": 1.0, "os": 1.0, "env_steps": 10, "decisions": 2},
        {"success": False, "spl": 0.0, "ne": 5.0, "os": 0.0, "env_steps": 20, "decisions": 3},
        {"success": True, "spl": 0.8, "ne": 2.0, "os": 1.0, "env_steps": 30, "decisions": 4},
    ]
    s = summarize_results(fake)
    check(abs(s["SR"] - 2 / 3) < 1e-9, "SR 与手算一致")
    check(abs(s["SPL"] - (0.5 + 0.0 + 0.8) / 3) < 1e-9, "SPL 与手算一致")
    check(abs(s["NE"] - (1 + 5 + 2) / 3) < 1e-9, "NE 与手算一致")
    check(abs(s["avg_steps"] - 20.0) < 1e-9, "平均步数与手算一致")
    check(abs(s["avg_decisions"] - 3.0) < 1e-9, "平均决策数与手算一致")
    check(s["n_success"] == 2 and s["n_episodes"] == 3, "成功数/总情节数与手算一致")
    records = [
        {"episode_id": "a", "hold": True, "rejected_stop": False, "label_valid": True},
        {"episode_id": "a", "hold": False, "rejected_stop": True, "label_valid": True},
        {"episode_id": "b", "hold": True, "rejected_stop": False, "label_valid": False},
    ]
    gate = gate_statistics(records, n_episodes=2)
    check(gate["n_retained"] == 2 and gate["n_hold"] == 2 and gate["n_rejected_stop"] == 1,
          "门控统计与手算一致")
    check(abs(gate["hold_rate"] - 1.0) < 1e-9, "hold 率 = hold/保留决策")
    lat = latency_stats([1.0, 2.0, 3.0, 4.0])
    check(abs(lat["mean_ms"] - 2.5) < 1e-9 and lat["n"] == 4, "延迟均值与样本数正确")


def check_jev_shapes() -> None:
    """状态/选项/完成分类特征维度与模型参数量。"""
    print("Jev-Lite 结构与闭集")
    check(STATE_DIM == 129, "状态向量 129 维（含 64 维条款哈希词袋）")
    check(OPTION_FEATURE_DIM == 102, "选项特征 102 维")
    check(DONE_FEATURE_DIM == 32, "完成分类特征 32 维")
    model = JevLiteModel(
        w_opt=np.zeros(OPTION_FEATURE_DIM), w_done=np.zeros(DONE_FEATURE_DIM)
    )
    check(model.n_params <= 3000, f"参数量 {model.n_params} ≤3000")
    probs = softmax(np.array([0.0, 1.0, 2.0]))
    check(abs(float(probs.sum()) - 1.0) < 1e-9, "闭集 softmax 概率和为 1")
    cfg, scene, pose = _small_scene()
    peaks, _, pano_d, pano_c = propose_peaks(scene, pose[0], pose[1], pose[2], cfg)
    from .env import Observation

    obs = Observation(pose=pose, pano_depth=pano_d, pano_cls=pano_c,
                      front_feat=front_rgb_feature(pano_d, pano_c, cfg.render))
    info = parse_instruction("进入客厅，在沙发旁停下。")
    ctx = make_context(info, AgentState(), obs, scene.width_m, scene.height_m, "select")
    opt_mat = build_option_matrix(ctx, peaks, cfg)
    check(opt_mat.shape[0] == len(peaks) + 1, "闭集选项数 = 峰值数 + stop")
    check(build_state_vector(ctx).shape == (STATE_DIM,), "状态向量维度一致")
    check(1.0 in opt_mat[:, OPTION_FEATURE_DIM - 2], "stop 选项有 stop_flag 特征")


def check_reproducibility() -> None:
    """固定种子下 CWP 与 episode 评测可复现。"""
    print("可复现性")
    cfg, scene, pose = _small_scene()
    p1, h1, _, _ = propose_peaks(scene, pose[0], pose[1], pose[2], cfg)
    p2, h2, _, _ = propose_peaks(scene, pose[0], pose[1], pose[2], cfg)
    check(np.allclose(h1, h2) and len(p1) == len(p2), "同一位姿 CWP 热图/峰值可复现")
    scenes = build_all_scenes(cfg)
    eps = sample_episode(scenes[18], 0, np.random.default_rng(cfg.seed + 11), cfg, "val_unseen")
    if eps is not None:
        model = JevLiteModel(w_opt=np.zeros(OPTION_FEATURE_DIM),
                             w_done=np.zeros(DONE_FEATURE_DIM))
        r1 = run_episode(scenes[18], eps, cfg, model, "full", seed=cfg.seed + 5)
        r2 = run_episode(scenes[18], eps, cfg, model, "full", seed=cfg.seed + 5)
        check(r1.success == r2.success and abs(r1.ne - r2.ne) < 1e-9
              and r1.env_steps == r2.env_steps, "相同种子的 episode 评测结果一致")


def main() -> int:
    """顺序执行全部自检。"""
    print("=" * 60)
    print("PolarNav-Sim 自检（python -m navchoice.selfcheck）")
    print("=" * 60)
    check_geometry()
    check_render()
    check_cwp()
    check_executor()
    check_gate()
    check_skills()
    check_astar()
    check_metrics()
    check_jev_shapes()
    check_reproducibility()
    print("-" * 60)
    print(f"[selfcheck] 全部 {_N_CHECK} 项断言通过 ✔")
    return 0


if __name__ == "__main__":
    sys.exit(main())
