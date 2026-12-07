"""评测入口：主结果 / 消融 / 门控统计 / 覆盖诊断 / 延迟 / 示例决策与附图数据。

用法::

    python scripts/run_eval.py            # 完整规模（val-unseen 60 episodes × 8 方法）
    python scripts/run_eval.py --quick    # 快速模式

输出（完整模式）：
* ``03_数据/tables/engine_main_results.csv``
* ``03_数据/tables/engine_ablation.csv``
* ``03_数据/tables/engine_gate.csv``
* ``03_数据/tables/engine_latency.csv``
* ``03_数据/tables/engine_coverage.csv``
* ``03_数据/tables/engine_figure_data.csv``
* ``03_数据/processed/sim/run_log_full.jsonl``
* ``_work/engine/one_decision_heatmap.npz``、``_work/engine/one_decision.json``
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROG_DIR = Path(__file__).resolve().parents[1]
if str(PROG_DIR) not in sys.path:
    sys.path.insert(0, str(PROG_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from navchoice.config import default_config, output_dirs  # noqa: E402
from navchoice.cwp import coverage_diagnostic, propose_peaks, reference_points_from_path  # noqa: E402
from navchoice.dataset import read_episodes_jsonl  # noqa: E402
from navchoice.env import PolarNavSim  # noqa: E402
from navchoice.result_export import build_figure_data  # noqa: E402
from navchoice.geometry import (  # noqa: E402
    bfs_geodesic,
    cast_panorama,
    geodesic_path,
    resample_path_world,
    world_to_cell,
)
from navchoice.jev import (  # noqa: E402
    AgentState,
    JevLiteModel,
    build_done_vector,
    build_option_matrix,
    make_context,
    option_strings,
    softmax,
)
from navchoice.metrics import (  # noqa: E402
    combined_latency,
    gate_statistics,
    latency_stats,
    summarize_results,
)
from navchoice.policies import run_episode  # noqa: E402
from navchoice.render import front_rgb_feature  # noqa: E402
from navchoice.scenes import Scene, build_all_scenes  # noqa: E402
from navchoice.skills import parse_instruction  # noqa: E402

#: 主结果方法顺序（契约要求）
METHOD_ORDER = [
    "full", "CWP-only", "no-gate", "no-skill", "no-Jev",
    "geodesic-label", "only-SFT", "no-1m-cap",
]

METHOD_CN = {
    "full": "本方法（CWP+Jev+门控）",
    "CWP-only": "CWP-only（最高分峰值贪心）",
    "no-gate": "无门控",
    "no-skill": "无技能提示切换",
    "no-Jev": "无Jev（随机合法峰值）",
    "geodesic-label": "无A*标注（测地标签训练）",
    "only-SFT": "仅SFT（不跑DAPO）",
    "no-1m-cap": "无1m执行上限",
}

ABLATION_METHODS = ["full", "no-gate", "no-Jev", "no-skill", "geodesic-label",
                    "only-SFT", "no-1m-cap"]


def _load_models(dirs: dict[str, Path]) -> dict[str, JevLiteModel | None]:
    """加载三个训练模型：DAPO（主方法）、SFT（仅SFT）、测地标签消融。"""
    engine = dirs["engine"]
    models: dict[str, JevLiteModel | None] = {
        "full": JevLiteModel.load(engine / "model_dapo.npz"),
        "no-gate": JevLiteModel.load(engine / "model_dapo.npz"),
        "no-skill": JevLiteModel.load(engine / "model_dapo.npz"),
        "no-1m-cap": JevLiteModel.load(engine / "model_dapo.npz"),
        "only-SFT": JevLiteModel.load(engine / "model_sft.npz"),
        "geodesic-label": JevLiteModel.load(engine / "model_geo.npz"),
        "CWP-only": None,
        "no-Jev": None,
    }
    return models


def evaluate_methods(
    scenes_by_id: dict[int, Scene],
    episodes,
    cfg,
    models: dict[str, JevLiteModel | None],
    verbose: bool = False,
) -> dict[str, list]:
    """在 val-unseen 情节上依次运行全部方法，返回逐情节结果。"""
    results: dict[str, list] = {}
    for method in METHOD_ORDER:
        t0 = time.perf_counter()
        out = []
        for i, ep in enumerate(episodes):
            scene = scenes_by_id[ep.scene_id]
            out.append(
                run_episode(
                    scene,
                    ep,
                    cfg,
                    models.get(method),
                    method,
                    seed=cfg.seed + 991 + i * 7919,
                    collect_records=(method == "full"),
                )
            )
        results[method] = out
        summary = summarize_results(out)
        print(
            f"  {method:14s} SR={summary['SR']:.3f} SPL={summary['SPL']:.3f} "
            f"NE={summary['NE']:.2f} OS={summary['OS']:.3f} "
            f"steps={summary['avg_steps']:.1f} ({time.perf_counter() - t0:.1f}s)"
        )
    return results


def _build_coverage_poses(
    scenes: list[Scene], cfg
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造 500 个覆盖诊断位姿及其“前方 ≥2.2 m 首个真值位置”参考点。

    Returns:
        ``(poses (N,3), refs (N,2), scene_ids (N,))``。
    """
    rng = np.random.default_rng(cfg.seed + 2027)
    target = cfg.data.n_coverage_poses
    cap = cfg.data.coverage_max_per_scene
    per_scene: dict[int, int] = {s.scene_id: 0 for s in scenes}
    poses: list[tuple[float, float, float]] = []
    refs: list[np.ndarray] = []
    scene_ids: list[int] = []
    cache: dict[tuple[int, int, int], np.ndarray] = {}
    attempts = 0
    while len(poses) < target and attempts < target * 40:
        attempts += 1
        scene = scenes[attempts % len(scenes)]
        if per_scene[scene.scene_id] >= cap:
            if all(per_scene[s.scene_id] >= cap for s in scenes):
                break
            continue
        lm = scene.landmarks[int(rng.integers(0, len(scene.landmarks)))]
        gr, gc = world_to_cell(lm.approach[0], lm.approach[1], scene.res)
        key = (scene.scene_id, gr, gc)
        field = cache.get(key)
        if field is None:
            field = bfs_geodesic(scene.occ, (gr, gc), scene.res)
            cache[key] = field
        k = int(rng.integers(0, scene.free_cells.shape[0]))
        sx, sy = scene.free_cells[k]
        sr, sc = world_to_cell(float(sx), float(sy), scene.res)
        if field[sr, sc] < 6.0 or field[sr, sc] < 0:
            continue
        path = resample_path_world(geodesic_path(field, (sr, sc)), scene.res)
        if path.shape[0] < 30:
            continue
        j = int(rng.integers(5, path.shape[0] - 5))
        heading = float(np.arctan2(path[j + 2, 1] - path[j - 2, 1],
                                   path[j + 2, 0] - path[j - 2, 0]))
        pose = (float(path[j, 0]), float(path[j, 1]), heading)
        ref, valid = reference_points_from_path(np.asarray([pose]), path)
        if not bool(valid[0]):
            continue
        poses.append(pose)
        refs.append(ref[0])
        scene_ids.append(int(scene.scene_id))
        per_scene[scene.scene_id] += 1
    return (
        np.asarray(poses, dtype=np.float64),
        np.asarray(refs, dtype=np.float64),
        np.asarray(scene_ids, dtype=np.int64),
    )


def _save_one_decision(
    scenes_by_id: dict[int, Scene],
    episodes_by_id: dict,
    records: list[dict],
    model: JevLiteModel,
    cfg,
    engine_dir: Path,
    verbose: bool = False,
) -> dict:
    """保存一次真实决策的热图与结构化打分数据（供附图 2/图 3）。"""
    chosen = None
    for rec in records:
        if rec["n_peaks"] >= 3 and not rec["hold"] and rec["label_valid"]:
            chosen = rec
            if rec["n_peaks"] >= 4:
                break
    if chosen is None:
        chosen = records[0]
    ep = episodes_by_id[chosen["episode_id"]]
    scene = scenes_by_id[ep.scene_id]
    x, y, theta = chosen["pose"]
    pano_d, pano_c = cast_panorama(
        scene.occ, scene.sem, x, y, theta, scene.res,
        n_rays=cfg.render.n_pano_rays, max_range=cfg.render.max_range,
        step=cfg.render.ray_step,
    )
    peaks, heat, _, _ = propose_peaks(scene, x, y, theta, cfg, pano=(pano_d, pano_c))
    feat = front_rgb_feature(pano_d, pano_c, cfg.render)
    from navchoice.env import Observation

    obs = Observation(pose=(x, y, theta), pano_depth=pano_d, pano_cls=pano_c, front_feat=feat)
    info = parse_instruction(ep.instruction)
    state = AgentState(clause_idx=int(chosen["clause_idx"]))
    ctx = make_context(info, state, obs, scene.width_m, scene.height_m, str(chosen["skill"]))
    opt_mat = build_option_matrix(ctx, peaks, cfg)
    done_vec = build_done_vector(ctx, peaks)
    scores = opt_mat @ model.w_opt
    probs = softmax(scores)
    done_prob = model.done_prob(done_vec)
    payload = {
        "episode_id": ep.episode_id,
        "scene_id": int(scene.scene_id),
        "instruction": ep.instruction,
        "clauses": ep.clauses,
        "clause_idx": int(chosen["clause_idx"]),
        "n_clauses": int(info.n_clauses),
        "clause_text": ctx.clause_text,
        "skill": str(chosen["skill"]),
        "pose": [round(float(x), 3), round(float(y), 3), round(float(np.degrees(theta)), 2)],
        "state": {
            "instruction_chars": len(ep.instruction),
            "remaining_clauses": int(info.n_clauses - 1 - state.clause_idx),
            "n_history": len(state.history),
            "last_action_result": int(state.last_result),
            "avoid_heading": state.avoid_heading,
            "front_feat_16": [round(float(v), 4) for v in feat],
            "visible_landmarks": [int(v) for v in ctx.visible],
            "min_visible_dist": [round(float(v), 3) if v < 90 else None for v in ctx.min_dist],
        },
        "peaks": [p.to_dict() for p in peaks],
        "option_strings": option_strings(peaks),
        "option_scores": [round(float(v), 5) for v in scores],
        "option_probs": [round(float(v), 5) for v in probs],
        "chosen_idx": int(chosen["chosen_label"]),
        "chosen_stop": bool(chosen["chosen_stop"]),
        "done_prob": round(float(done_prob), 4),
        "gate_result": str(chosen["gate_result"]),
        "gate_hold": bool(chosen["hold"]),
        "gate_rejected_stop": bool(chosen["rejected_stop"]),
        "heatmap_axes": {
            "azimuth_bins_deg": [round(-180.0 + (h + 0.5) * cfg.cwp.az_bin_deg, 2)
                                 for h in range(cfg.cwp.n_az_bins)],
            "distance_bins_m": [round((k + 1) * cfg.cwp.dist_step, 3)
                                for k in range(cfg.cwp.n_dist_bins)],
        },
        "front_feat_16": [round(float(v), 4) for v in feat],
    }
    np.savez(
        engine_dir / "one_decision_heatmap.npz",
        heatmap=heat.astype(np.float32),
        pose=np.asarray([x, y, theta], dtype=np.float64),
        pano_depth=pano_d,
        pano_cls=pano_c,
        peak_world=np.asarray([p.world_xy for p in peaks], dtype=np.float64).reshape(-1, 2),
        peak_scores=np.asarray([p.score for p in peaks], dtype=np.float64),
    )
    (engine_dir / "one_decision.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    if verbose:
        print(f"  one_decision: {ep.episode_id} clause={payload['clause_idx']} "
              f"peaks={len(peaks)} gate={payload['gate_result']}")
    return payload


def main(argv: list[str] | None = None) -> dict:
    """运行完整评测并写出全部表格。"""
    parser = argparse.ArgumentParser(description="CWP+Jev 闭环评测")
    parser.add_argument("--quick", action="store_true", help="快速模式")
    parser.add_argument("--verbose", action="store_true", help="打印更多日志")
    args = parser.parse_args(argv)
    cfg = default_config().scaled_quick() if args.quick else default_config()
    dirs = output_dirs(args.quick)
    t0 = time.perf_counter()

    scenes = build_all_scenes(cfg)
    scenes_by_id = {s.scene_id: s for s in scenes}
    episodes = read_episodes_jsonl(dirs["sim"] / "episodes_val_unseen.jsonl")
    episodes_by_id = {ep.episode_id: ep for ep in episodes}
    models = _load_models(dirs)
    print(f"[run_eval] val-unseen {len(episodes)} episodes / {len(METHOD_ORDER)} 方法")
    results = evaluate_methods(scenes_by_id, episodes, cfg, models, verbose=args.verbose)

    # ---------------- 主结果表 ----------------
    main_rows: list[dict] = []
    for method in METHOD_ORDER:
        summary = summarize_results(results[method])
        main_rows.append({
            "method": method,
            "method_cn": METHOD_CN[method],
            "scale": f"{summary['n_episodes']} episodes (val-unseen)",
            "SR": round(float(summary["SR"]), 4),
            "SPL": round(float(summary["SPL"]), 4),
            "NE": round(float(summary["NE"]), 3),
            "OS": round(float(summary["OS"]), 4),
            "avg_steps": round(float(summary["avg_steps"]), 2),
            "n_success": int(summary["n_success"]),
            "n_episodes": int(summary["n_episodes"]),
            "avg_decisions": round(float(summary["avg_decisions"]), 2),
        })
    main_df = pd.DataFrame(main_rows)
    main_df.to_csv(dirs["tables"] / "engine_main_results.csv", index=False,
                   encoding="utf-8", float_format="%.4f")

    # ---------------- 消融表（与主结果同源） ----------------
    base = {row["method"]: row for row in main_rows}
    abl_rows: list[dict] = []
    for method in ABLATION_METHODS:
        row = base[method]
        abl_rows.append({
            "method": method,
            "method_cn": METHOD_CN[method],
            "SR": row["SR"],
            "SPL": row["SPL"],
            "NE": row["NE"],
            "OS": row["OS"],
            "delta_SR": round(float(row["SR"] - base["full"]["SR"]), 4),
            "delta_SPL": round(float(row["SPL"] - base["full"]["SPL"]), 4),
            "n_episodes": row["n_episodes"],
        })
    pd.DataFrame(abl_rows).to_csv(dirs["tables"] / "engine_ablation.csv", index=False,
                                  encoding="utf-8", float_format="%.4f")

    # ---------------- 门控统计（完整系统逐决策日志） ----------------
    full_records = [
        rec.to_dict() for res in results["full"] for rec in res.records
    ]
    gate = gate_statistics(full_records, n_episodes=len(results["full"]))
    pd.DataFrame([gate]).to_csv(dirs["tables"] / "engine_gate.csv", index=False,
                                encoding="utf-8", float_format="%.4f")

    # ---------------- 延迟 ----------------
    lat_cwp = [v for res in results["full"] for v in res.lat_cwp_ms]
    lat_jev = [v for res in results["full"] for v in res.lat_jev_ms]
    lat_gate = [v for res in results["full"] for v in res.lat_gate_ms]
    lat_total = combined_latency(lat_cwp, lat_jev)
    lat_total = [lat_total[i] + (lat_gate[i] if i < len(lat_gate) else 0.0)
                 for i in range(len(lat_total))]
    latency_rows = []
    for stage, values, note in (
        ("CWP(渲染+热图+NMS)", lat_cwp, "12 视角渲染 + 120×12 热图 + NMS"),
        ("Jev打分(特征+softmax)", lat_jev, "状态/选项特征 + 闭集 softmax + 完成概率"),
        ("条款门控", lat_gate, "三条门控规则"),
        ("决策合计", lat_total, "单次决策 CWP+Jev+门控"),
    ):
        stat = latency_stats(values)
        latency_rows.append({"stage": stage, "mean_ms": stat["mean_ms"],
                             "p95_ms": stat["p95_ms"], "n": stat["n"], "note": note})
    latency_rows.append({"stage": "参考:Jev-4B 接口(A800)", "mean_ms": 70.0,
                         "p95_ms": 70.0, "n": 0,
                         "note": "现有技术文献引用，未实测，仅作量级对照"})
    latency_rows.append({"stage": "参考:CWP+Jev-4B(A800)", "mean_ms": 80.0,
                         "p95_ms": 80.0, "n": 0,
                         "note": "现有技术文献引用，未实测，仅作量级对照"})
    pd.DataFrame(latency_rows).to_csv(dirs["tables"] / "engine_latency.csv", index=False,
                                      encoding="utf-8", float_format="%.4f")

    # ---------------- 覆盖诊断（500 位姿 / 24 场景） ----------------
    cov_poses, cov_refs, cov_scene_ids = _build_coverage_poses(scenes, cfg)
    coverage_rows: list[dict] = []
    for variant in ("official", "probe_noise_plus", "probe_noise_plusplus"):
        row = coverage_diagnostic_any(scenes, cov_poses, cov_refs, cov_scene_ids, cfg, variant)
        coverage_rows.append(row)
    pd.DataFrame(coverage_rows).to_csv(dirs["tables"] / "engine_coverage.csv", index=False,
                                       encoding="utf-8", float_format="%.4f")

    # ---------------- 示例决策（附图 2/3 真实数据） ----------------
    one_decision = _save_one_decision(
        scenes_by_id, episodes_by_id, full_records, models["full"], cfg,
        dirs["engine"], verbose=args.verbose,
    )

    # ---------------- 附图绘图数据 ----------------
    composition = {}
    stats_path = dirs["engine"] / "dataset_stats.json"
    if stats_path.exists():
        composition = json.loads(stats_path.read_text(encoding="utf-8"))
    train_logs: list[dict] = []
    train_table = dirs["tables"] / "engine_train.csv"
    if train_table.exists():
        train_df = pd.read_csv(train_table)
        for _, r in train_df.iterrows():
            if str(r["section"]) in ("sft_train", "sft_val", "dapo"):
                train_logs.append({
                    "split": str(r["section"]), "step": r["step"], "ce": r["ce"],
                    "acc": r["acc"], "done_acc": r["done_acc"], "reward": r["reward"],
                })
    fig_rows = build_figure_data(main_rows, abl_rows, latency_rows, coverage_rows,
                                 composition, train_logs)
    pd.DataFrame(fig_rows).to_csv(dirs["tables"] / "engine_figure_data.csv", index=False,
                                  encoding="utf-8", float_format="%.4f")

    # ---------------- 逐情节日志（完整系统） ----------------
    with (dirs["sim"] / "run_log_full.jsonl").open("w", encoding="utf-8") as f:
        for res in results["full"]:
            payload = res.to_dict()
            payload["decisions"] = [rec.to_dict() for rec in res.records]
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    summary = {
        "n_episodes": len(episodes),
        "main_results": main_rows,
        "gate": gate,
        "latency": latency_rows,
        "coverage": coverage_rows,
        "one_decision_episode": one_decision["episode_id"],
        "one_decision_gate": one_decision["gate_result"],
        "eval_seconds": round(time.perf_counter() - t0, 2),
    }
    (dirs["engine"] / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"[run_eval] 主结果 SR={base['full']['SR']:.3f} / SPL={base['full']['SPL']:.3f} "
          f"/ NE={base['full']['NE']:.2f} / 门控 hold={gate['hold_rate']:.3f} "
          f"/ rejstop={gate['rejected_stop_rate']:.4f} / 覆盖 "
          f"{coverage_rows[0]['n_covered']}/{coverage_rows[0]['n_poses']} / "
          f"用时 {summary['eval_seconds']}s")
    return summary


def coverage_diagnostic_any(
    scenes: list[Scene],
    poses: np.ndarray,
    refs: np.ndarray,
    scene_ids: np.ndarray,
    cfg,
    variant: str,
) -> dict:
    """对混合场景位姿做覆盖诊断（按位姿所属场景分组统计后合并）。"""
    scene_by_id = {s.scene_id: s for s in scenes}
    n = 0
    n_cov = 0
    for sid in np.unique(scene_ids):
        scene = scene_by_id[int(sid)]
        mask = scene_ids == sid
        row = coverage_diagnostic(scene, poses[mask], refs[mask], cfg, variant)
        n += int(row["n_poses"])
        n_cov += int(row["n_covered"])
    return {
        "method": {"official": "官方式(CWP)",
                   "probe_noise_plus": "探针1(噪声+)",
                   "probe_noise_plusplus": "探针2(噪声++)"}[variant],
        "variant": variant,
        "n_poses": n,
        "n_covered": n_cov,
        "coverage_rate": round(n_cov / max(n, 1), 4),
        "n_scenes": len(np.unique(scene_ids)),
    }


if __name__ == "__main__":
    main()
