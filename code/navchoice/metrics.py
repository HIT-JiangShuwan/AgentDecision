"""评测指标：SR / SPL / NE / OS、hold 率、rejected-stop 率、覆盖率与延迟统计。

指标定义（与 R2R-CE / VLN-CE 一致）：

* **SR**（成功率）：到达停止决策且终止位置到目标的测地距离 ≤3.0 m 的情节占比；
* **SPL**（成功加权路径长度）：``SR_i × l_i / max(l_i, p_i)``，``l_i`` 为起点到目标的
  最短测地距离，``p_i`` 为实际行驶路程（米）；
* **NE**（导航误差）：终止位置到目标的测地距离（米）；
* **OS**（oracle 成功率）：轨迹中任意时刻曾进入成功半径 3.0 m 的情节占比；
* **hold 率**：门控保持（不执行动作）的决策占有效决策的比例；
* **rejected-stop 率**：被门控拒绝的 stop 决策占全部决策的比例。
"""

from __future__ import annotations

from typing import Any

import numpy as np


def success_rate(results: list[dict[str, Any]] | list[Any]) -> float:
    """成功率。"""
    if not results:
        return 0.0
    return float(np.mean([_get(r, "success") for r in results]))


def _get(obj: Any, key: str) -> Any:
    """兼容 dataclass / dict 的字段读取。"""
    if isinstance(obj, dict):
        return obj[key]
    return getattr(obj, key)


def summarize_results(results: list[Any]) -> dict[str, float | int]:
    """把一组 episode 结果汇总为评测指标。"""
    n = len(results)
    if n == 0:
        return {
            "SR": 0.0, "SPL": 0.0, "NE": 0.0, "OS": 0.0,
            "avg_steps": 0.0, "n_success": 0, "n_episodes": 0, "avg_decisions": 0.0,
        }
    successes = [bool(_get(r, "success")) for r in results]
    spls = [float(_get(r, "spl")) for r in results]
    nes = [float(_get(r, "ne")) for r in results]
    oss = [float(_get(r, "os")) for r in results]
    steps = [float(_get(r, "env_steps")) for r in results]
    decisions = [float(_get(r, "decisions")) for r in results]
    return {
        "SR": float(np.mean(successes)),
        "SPL": float(np.mean(spls)),
        "NE": float(np.mean(nes)),
        "OS": float(np.mean(oss)),
        "avg_steps": float(np.mean(steps)),
        "n_success": int(np.sum(successes)),
        "n_episodes": int(n),
        "avg_decisions": float(np.mean(decisions)),
    }


def gate_statistics(
    records: list[dict[str, Any]], n_episodes: int
) -> dict[str, float | int]:
    """由逐决策日志统计门控：保留决策、hold、rejected-stop 及涉及情节。"""
    n_decisions = len(records)
    n_valid = sum(1 for r in records if bool(r.get("label_valid", True)))
    n_hold = sum(1 for r in records if bool(r.get("hold", False)))
    n_rejected = sum(1 for r in records if bool(r.get("rejected_stop", False)))
    eps_rej = {r.get("episode_id") for r in records if bool(r.get("rejected_stop", False))}
    n_eps_rej = len(eps_rej)
    return {
        "n_decisions": int(n_decisions),
        "n_retained": int(n_valid),
        "n_hold": int(n_hold),
        "hold_rate": round(n_hold / max(n_valid, 1), 4),
        "n_rejected_stop": int(n_rejected),
        "rejected_stop_rate": round(n_rejected / max(n_decisions, 1), 4),
        "n_episodes_rejstop": int(n_eps_rej),
        "rejstop_ep_rate": round(n_eps_rej / max(n_episodes, 1), 4),
        "n_episodes": int(n_episodes),
        "hold_episodes": int(len({r.get("episode_id") for r in records if bool(r.get("hold", False))})),
    }


def latency_stats(values_ms: list[float]) -> dict[str, float | int]:
    """延迟统计：均值 / P95 / 样本数。"""
    if not values_ms:
        return {"mean_ms": 0.0, "p95_ms": 0.0, "n": 0}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "n": int(arr.size),
    }


def combined_latency(cwp_ms: list[float], jev_ms: list[float]) -> list[float]:
    """逐决策 CWP+Jev 合计延迟序列。"""
    n = min(len(cwp_ms), len(jev_ms))
    return [float(cwp_ms[i]) + float(jev_ms[i]) for i in range(n)]


def coverage_summary(rows: list[dict[str, Any]], n_poses: int) -> dict[str, float | int]:
    """覆盖诊断汇总（覆盖率 = 被覆盖位姿 / 总位姿）。"""
    out: dict[str, float | int] = {"n_poses": int(n_poses)}
    for row in rows:
        key = str(row.get("variant", "official"))
        out[f"coverage_{key}"] = float(row.get("coverage_rate", 0.0))
        out[f"covered_{key}"] = int(row.get("n_covered", 0))
    return out
