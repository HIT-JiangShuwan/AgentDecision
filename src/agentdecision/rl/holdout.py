"""val_unseen 按场景留出。留出场景不进 DAgger，也不进 RL。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

HOLDOUT_SCENES = ("EU6Fwq7SyZv", "x8F5xyUWy9e", "8194nk5LbLH")
# 贪心成功给 0.8、失败给 0.2，这样第一轮就落在 (0.1, 0.9) 里。
# 若直接用 0 和 1，通过率过滤会把全部 episode 排除。
PASS_PRIOR_SUCCESS = 0.8
PASS_PRIOR_FAILURE = 0.2


def scene_of(row: dict[str, Any]) -> str:
    return str(row["scene_id"])


def load_progress(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "scene_id" in row:
            rows.append(row)
    return rows


def split_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    holdout = [row for row in rows if scene_of(row) in HOLDOUT_SCENES]
    train = [row for row in rows if scene_of(row) not in HOLDOUT_SCENES]
    return {"holdout": holdout, "train": train}


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {"episodes": 0, "SR": 0.0, "SPL": 0.0, "wrong_stop": 0.0, "timeout": 0.0}
    success = [float(row["success"]) >= 0.5 for row in rows]
    timeout = [bool(row.get("step_limit")) for row in rows]
    wrong_stop = [not ok and not limit for ok, limit in zip(success, timeout)]
    return {
        "episodes": float(len(rows)),
        "SR": sum(success) / len(rows),
        "SPL": sum(float(row["spl"]) for row in rows) / len(rows),
        "wrong_stop": sum(wrong_stop) / len(rows),
        "timeout": sum(timeout) / len(rows),
    }


def initial_pass_rate(greedy_success: bool) -> float:
    return PASS_PRIOR_SUCCESS if greedy_success else PASS_PRIOR_FAILURE


def eligible(pass_rate: float) -> bool:
    return 0.1 < float(pass_rate) < 0.9


def train_queue(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """训练池里通过率落在开区间的 episode。没有实测通过率时用贪心先验。"""

    found = []
    for row in split_rows(rows)["train"]:
        if "pass_rate" in row:
            rate = float(row["pass_rate"])
        else:
            rate = initial_pass_rate(float(row["success"]) >= 0.5)
        if eligible(rate):
            found.append({**row, "pass_rate": rate})
    return found


def write_split(progress: Path, dest: Path) -> dict[str, Any]:
    rows = load_progress(progress)
    parts = split_rows(rows)
    payload = {
        "holdout_scenes": list(HOLDOUT_SCENES),
        "holdout": summarize(parts["holdout"]),
        "train": summarize(parts["train"]),
        "holdout_ids": [
            {"scene_id": row["scene_id"], "episode_id": int(row["episode_id"])} for row in parts["holdout"]
        ],
        "train_ids": [
            {"scene_id": row["scene_id"], "episode_id": int(row["episode_id"]), "success": float(row["success"])}
            for row in parts["train"]
        ],
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def first_keys(progress: Path, limit: int) -> list[dict[str, int | str]]:
    rows = load_progress(progress)[:limit]
    return [{"scene_id": row["scene_id"], "episode_id": int(row["episode_id"])} for row in rows]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="写出 val_unseen 的场景留出")
    parser.add_argument("--progress", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    payload = write_split(Path(args.progress), Path(args.output))
    print(
        f"holdout {int(payload['holdout']['episodes'])} SR={payload['holdout']['SR']:.3f} "
        f"train {int(payload['train']['episodes'])} SR={payload['train']['SR']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
