"""把重放结果对齐到 official003 的 progress，并汇总 CWP / Jev 的 argmax 一致率。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .holdout import first_keys, load_progress

AGREEMENT_MIN = 0.995


def align_episodes(baseline: list[dict[str, Any]], replay: list[dict[str, Any]]) -> dict[str, Any]:
    base = {(str(row["scene_id"]), int(row["episode_id"])): row for row in baseline}
    mismatches = []
    matched = 0
    for row in replay:
        key = (str(row["scene_id"]), int(row["episode_id"]))
        ref = base.get(key)
        if ref is None:
            mismatches.append({"scene_id": key[0], "episode_id": key[1], "reason": "missing-baseline"})
            continue
        same_success = (float(ref["success"]) >= 0.5) == (float(row["success"]) >= 0.5)
        same_steps = int(ref["steps"]) == int(row["steps"])
        if same_success and same_steps:
            matched += 1
            continue
        mismatches.append(
            {
                "scene_id": key[0],
                "episode_id": key[1],
                "baseline_success": float(ref["success"]),
                "replay_success": float(row["success"]),
                "baseline_steps": int(ref["steps"]),
                "replay_steps": int(row["steps"]),
            }
        )
    total = len(replay)
    return {
        "episodes": total,
        "matched": matched,
        "match_rate": matched / total if total else 0.0,
        "mismatches": mismatches,
    }


def agreement(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {"decisions": 0.0, "matches": 0.0, "rate": 0.0, "accepted": 0.0}
    matches = sum(1 for row in rows if row.get("match"))
    rate = matches / len(rows)
    return {
        "decisions": float(len(rows)),
        "matches": float(matches),
        "rate": rate,
        "accepted": float(rate >= AGREEMENT_MIN),
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_report(
    *,
    baseline: Path,
    replay: Path,
    cwp_log: Path,
    jev_log: Path,
    dest: Path,
    limit: int,
) -> dict[str, Any]:
    base_rows = load_progress(baseline)[:limit]
    report = {
        "episodes": align_episodes(base_rows, load_progress(replay)),
        "cwp_bf16": agreement(load_jsonl(cwp_log)),
        "jev_patch": agreement(load_jsonl(jev_log)),
        "agreement_min": AGREEMENT_MIN,
    }
    report["numerics_locked"] = bool(report["episodes"]["match_rate"] == 1.0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="锁定 official003 数值或汇总重放")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--write-ids", default="")
    parser.add_argument("--replay", default="")
    parser.add_argument("--cwp-log", default="")
    parser.add_argument("--jev-log", default="")
    parser.add_argument("--output", default="")
    args = parser.parse_args(argv)
    if args.write_ids:
        keys = first_keys(Path(args.baseline), args.limit)
        dest = Path(args.write_ids)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(keys, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {len(keys)} ids to {dest}", flush=True)
        return
    if not args.replay or not args.output:
        raise SystemExit("汇总需要 --replay 和 --output")
    report = write_report(
        baseline=Path(args.baseline),
        replay=Path(args.replay),
        cwp_log=Path(args.cwp_log) if args.cwp_log else Path("/dev/null"),
        jev_log=Path(args.jev_log) if args.jev_log else Path("/dev/null"),
        dest=Path(args.output),
        limit=args.limit,
    )
    print(
        f"episodes {report['episodes']['matched']}/{report['episodes']['episodes']} "
        f"cwp {report['cwp_bf16']['rate']:.4f} jev {report['jev_patch']['rate']:.4f} "
        f"locked={report['numerics_locked']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
