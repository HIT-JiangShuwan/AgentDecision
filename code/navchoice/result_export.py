"""报告附图数据准备：把评测结果整理为附图脚本可直接读取的绘图数据。

输出 ``engine_figure_data.csv``（长表，列：figure/panel/series/metric/value/unit/note），
覆盖图2/图3 之外的附图（图4 数据组织统计、图5 主结果/消融/延迟、覆盖诊断），
图2/图3 使用 ``_work/engine/one_decision_heatmap.npz`` 与 ``one_decision.json``。
"""

from __future__ import annotations

from typing import Any


def build_figure_data(
    main_rows: list[dict[str, Any]],
    abl_rows: list[dict[str, Any]],
    latency_rows: list[dict[str, Any]],
    coverage_rows: list[dict[str, Any]],
    composition: dict[str, Any],
    train_logs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """构造 ``engine_figure_data.csv`` 的行列表。"""
    rows: list[dict[str, Any]] = []

    def add(figure: str, panel: str, series: str, metric: str, value: float,
            unit: str = "", note: str = "") -> None:
        rows.append({
            "figure": figure,
            "panel": panel,
            "series": series,
            "metric": metric,
            "value": round(float(value), 4),
            "unit": unit,
            "note": note,
        })

    # ---- 图4：数据组织统计（仿真训练支路） ----
    for key in (
        "n_scenes", "n_train_episodes", "n_train_pairs", "n_geodesic_pairs",
        "n_val_seen_pairs", "mean_clauses", "mean_astar_hops", "mean_route_m",
    ):
        if key in composition:
            add("fig4", "data", key, key, float(composition[key]), "", "仿真训练数据构成")
    # ---- 图5a：主结果 SR / SPL ----
    for row in main_rows:
        add("fig5", "a", str(row["method"]), "SR", float(row["SR"]), "ratio")
        add("fig5", "a", str(row["method"]), "SPL", float(row["SPL"]), "ratio")
    # ---- 图5b：消融 ΔSR ----
    for row in abl_rows:
        add("fig5", "b", str(row["method"]), "delta_SR", float(row["delta_SR"]), "ratio")
        add("fig5", "b", str(row["method"]), "SR", float(row["SR"]), "ratio")
    # ---- 图5c：延迟分解 ----
    for row in latency_rows:
        if row.get("n", 0) and "reference" not in str(row.get("stage", "")):
            add("fig5", "c", str(row["stage"]), "mean_ms", float(row["mean_ms"]), "ms")
            add("fig5", "c", str(row["stage"]), "p95_ms", float(row["p95_ms"]), "ms")
    # ---- 覆盖诊断 ----
    for row in coverage_rows:
        add("fig5", "coverage", str(row["method"]), "coverage_rate",
            float(row["coverage_rate"]), "ratio", "500 位姿覆盖诊断")
    # ---- 训练曲线（图4 附图用） ----
    for log in train_logs:
        split = str(log.get("split", "sft_train"))
        step = float(log.get("step", 0))
        if split.startswith("sft"):
            add("fig4", "curve", split, "ce", float(log.get("ce", 0.0)), "", f"step={int(step)}")
            add("fig4", "curve", split, "acc", float(log.get("acc", 0.0)), "", f"step={int(step)}")
        elif split == "dapo":
            add("fig4", "curve", split, "reward", float(log.get("reward", 0.0)), "",
                f"step={int(step)}")
            add("fig4", "curve", split, "SR", float(log.get("acc", 0.0)), "", f"step={int(step)}")
    return rows
