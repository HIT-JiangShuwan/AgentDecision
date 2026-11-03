"""离线几何评测：覆盖率、终点误差、空候选率。不跑 Habitat，也不报告 SR。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

from .traj_data import TrajExample, examples_from_gt
from .traj_lattice import (
    Anchor,
    build_anchors,
    oracle_anchor,
    path_deviation,
    propose_lattice,
)
from .traj_map import depth_to_ego_map
from .traj_schema import DEFAULT_K


def geometric_rows(examples: Sequence[TrajExample], anchors: Sequence[Anchor], k: int = DEFAULT_K) -> list[dict[str, Any]]:
    rows = []
    for example in examples:
        ego = depth_to_ego_map(example.depth) if example.depth is not None else None
        lattice = propose_lattice(anchors, ego, k)
        oracle_index, _cost = oracle_anchor(example.gt_pts, anchors)
        _cost, oracle_endpoint, oracle_mean = path_deviation(example.gt_pts, anchors[oracle_index].pts)
        rows.append({
            "oracle_hit": None,
            "net_endpoint": None,
            "lattice_endpoint": _top_endpoint(lattice, example.gt_pts),
            "oracle_endpoint": oracle_endpoint,
            "oracle_deviation": oracle_mean,
            "lattice_deviation": _top_deviation(lattice, example.gt_pts),
            "net_covered": None,
            "lattice_covered": _covered(lattice, example.gt_pts, 1.0),
            "net_covered_03": None,
            "lattice_covered_03": _covered(lattice, example.gt_pts, 0.3),
            "net_empty": None,
            "lattice_empty": len(lattice) == 0,
            "clearances": [item.clearance_min for item in lattice],
            "emitted": len(lattice),
        })
    return rows


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("没有可评测的局部轨迹")

    def mean(key: str) -> float | None:
        values = [row[key] for row in rows if row.get(key) is not None and math.isfinite(float(row[key]))]
        if not values:
            return None
        return round(float(sum(values) / len(values)), 6)

    def rate(key: str) -> float | None:
        values = [row[key] for row in rows if row.get(key) is not None]
        if not values:
            return None
        return round(float(sum(bool(value) for value in values) / len(values)), 6)

    clearances = []
    for row in rows:
        finite = [float(value) for value in row.get("clearances") or [] if math.isfinite(float(value))]
        if finite:
            clearances.append(min(finite))
    return {
        "count": len(rows),
        "oracle_pick_accuracy": rate("oracle_hit"),
        "endpoint_l2_net": mean("net_endpoint"),
        "endpoint_l2_lattice": mean("lattice_endpoint"),
        "endpoint_l2_oracle": mean("oracle_endpoint"),
        "path_deviation_lattice": mean("lattice_deviation"),
        "path_deviation_oracle": mean("oracle_deviation"),
        "coverage_at_1m": rate("lattice_covered") if rate("net_covered") is None else rate("net_covered"),
        "coverage_at_1m_net": rate("net_covered"),
        "coverage_at_1m_lattice": rate("lattice_covered"),
        "coverage_at_0_3m_net": rate("net_covered_03"),
        "coverage_at_0_3m_lattice": rate("lattice_covered_03"),
        "empty_candidate_rate": rate("lattice_empty") if rate("net_empty") is None else rate("net_empty"),
        "empty_candidate_rate_net": rate("net_empty"),
        "empty_candidate_rate_lattice": rate("lattice_empty"),
        "min_clearance_mean": None if not clearances else round(float(sum(clearances) / len(clearances)), 6),
        "mean_emitted": mean("emitted"),
    }


def _top_endpoint(candidates, gt) -> float | None:
    if not candidates:
        return None
    return path_deviation(gt, candidates[0].pts)[1]


def _top_deviation(candidates, gt) -> float | None:
    if not candidates:
        return None
    return path_deviation(gt, candidates[0].pts)[2]


def _covered(candidates, gt, threshold: float) -> bool:
    for candidate in candidates:
        if path_deviation(gt, candidate.pts)[1] <= threshold:
            return True
    return False


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="几何基线：lattice 对专家局部轨迹")
    parser.add_argument("--gt-json")
    parser.add_argument("--jsonl")
    parser.add_argument("--dataset", default="panovln")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit-episodes", type=int, default=60)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    anchors = build_anchors()
    stats = None
    if args.gt_json:
        examples, stats = examples_from_gt(
            args.gt_json,
            dataset=args.dataset,
            split=args.split,
            limit_episodes=args.limit_episodes,
            seed=args.seed,
        )
    elif args.jsonl:
        from .traj_data import read_jsonl

        examples = read_jsonl(args.jsonl)
    else:
        raise SystemExit("需要 --gt-json 或 --jsonl")
    report = summarize(geometric_rows(examples, anchors, args.k))
    payload = {
        "role": "lattice_geometry_only",
        "net_trained": False,
        "habitat_closed_loop": False,
        "claimed_habitat_sr": False,
        "split": args.split,
        "dataset": args.dataset,
        "k": args.k,
        "note": "只比较曲率栅格和专家局部轨迹，没有闭环 SR，也没有把 val/unseen 算进训练池。",
        **report,
    }
    if stats:
        payload["gt_stats"] = stats
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("count", "endpoint_l2_lattice", "endpoint_l2_oracle", "coverage_at_1m", "empty_candidate_rate")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
