"""留出场景上的贪心配对比较。回滚看 McNemar，不看 SR 的裸差值。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from .holdout import HOLDOUT_SCENES, load_progress, summarize


def mcnemar(baseline: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> dict[str, float]:
    """连续性校正的 McNemar。b 是新成功旧失败，c 是新失败旧成功。"""

    base = _by_key(baseline)
    new = _by_key(candidate)
    keys = [key for key in base if key in new]
    both_success = base_only = new_only = neither = 0
    for key in keys:
        old_ok = float(base[key]["success"]) >= 0.5
        new_ok = float(new[key]["success"]) >= 0.5
        if old_ok and new_ok:
            both_success += 1
        elif old_ok and not new_ok:
            base_only += 1
        elif new_ok and not old_ok:
            new_only += 1
        else:
            neither += 1
    discordant = base_only + new_only
    if discordant == 0:
        chi2 = 0.0
        p_value = 1.0
    else:
        chi2 = (abs(new_only - base_only) - 1) ** 2 / discordant
        chi2 = max(0.0, chi2)
        p_value = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "episodes": float(len(keys)),
        "both_success": float(both_success),
        "new_only": float(new_only),
        "base_only": float(base_only),
        "neither": float(neither),
        "chi2": chi2,
        "p_value": p_value,
        "worse": float(base_only > new_only and p_value < 0.05),
    }


def should_rollback(
    baseline: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    *,
    wrong_stop_rise: float = 0.03,
) -> dict[str, Any]:
    test = mcnemar(baseline, candidate)
    old = summarize(baseline)
    new = summarize(candidate)
    stop_rise = new["wrong_stop"] - old["wrong_stop"]
    rollback = bool(test["worse"]) or stop_rise > wrong_stop_rise
    return {
        "rollback": rollback,
        "wrong_stop_rise": stop_rise,
        "baseline": old,
        "candidate": new,
        "mcnemar": test,
    }


def holdout_only(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if str(row["scene_id"]) in HOLDOUT_SCENES]


def _by_key(rows: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    return {(str(row["scene_id"]), int(row["episode_id"])): row for row in rows}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="留出场景贪心结果的配对检验")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    report = should_rollback(
        holdout_only(load_progress(args.baseline)),
        holdout_only(load_progress(args.candidate)),
    )
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"rollback={report['rollback']} p={report['mcnemar']['p_value']:.4f} "
        f"wrong_stop_rise={report['wrong_stop_rise']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
