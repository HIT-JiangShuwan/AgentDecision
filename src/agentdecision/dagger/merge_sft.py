"""把 DAgger 的三个切分合成一份训练 JSONL。

删掉专家走满步数、决策过多或只有一步的 episode，套用人工剔除名单，
并把 val 的编号和前景图改成匿名名字。
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

_TRAIN_LINE = re.compile(r"^rank (\d+) steps=(\d+) decisions=(\d+) wrote=(\d+)\s*$")
_VAL_LINE = re.compile(r"^rank \d+ (\S+) steps=(\d+) decisions=(\d+)\s*$")
_VAL_ID = re.compile(r"^(val_seen|val_unseen)_(.+)_(\d+)$")
SPLITS = ("train", "val_seen", "val_unseen")


def keep_episode(*, steps: int, decisions: int) -> bool:
    """整条 episode 是否进入训练。卡死、过长和空轨迹都丢掉。"""

    if steps >= 200 or steps <= 1 or decisions > 30:
        return False
    return True


def parse_train_log(text: str, rank: int) -> list[dict[str, int]]:
    """按 wrote 累计值把匿名编号切成 episode 区间，区间是 [start, end)。"""

    episodes: list[dict[str, int]] = []
    cursor = 0
    for line in text.splitlines():
        matched = _TRAIN_LINE.match(line)
        if matched is None or int(matched.group(1)) != rank:
            continue
        steps, decisions, wrote = (int(matched.group(index)) for index in (2, 3, 4))
        episodes.append({"start": cursor, "end": wrote, "steps": steps, "decisions": decisions})
        cursor = wrote
    return episodes


def parse_val_log(text: str) -> dict[str, dict[str, int]]:
    found: dict[str, dict[str, int]] = {}
    for line in text.splitlines():
        matched = _VAL_LINE.match(line)
        if matched is None:
            continue
        found[matched.group(1)] = {"steps": int(matched.group(2)), "decisions": int(matched.group(3))}
    return found


def val_episode_key(sample_id: str) -> str | None:
    matched = _VAL_ID.match(sample_id)
    if matched is None:
        return None
    return f"{matched.group(1)}_{matched.group(2)}"


def _pool_row(scene: str, episode_id: int, split: str) -> dict[str, Any]:
    return {
        "scene_id": scene,
        "episode_id": episode_id,
        "split": split,
        "success": 0,
        "spl": 0.0,
        "step_limit": False,
    }


def scene_episode(identity: str) -> tuple[str, int]:
    scene, episode = identity.rsplit("_", 1)
    return scene, int(episode)


def _progress_files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(path.glob("rank*/progress.json"))
    return [path] if path.is_file() else []


def eval_drop_keys(path: Path) -> set[tuple[str, int]]:
    """评测里未成功、NE 大于 3 米、过长或只有一步的 val_unseen episode。"""

    files = _progress_files(path)
    if not files:
        return set()
    found: set[tuple[str, int]] = set()
    for progress in files:
        found |= _eval_drop_file(progress)
    return found


def _eval_drop_file(path: Path) -> set[tuple[str, int]]:
    found: set[tuple[str, int]] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "scene_id" not in row:
            continue
        steps = int(row.get("steps") or 0)
        decisions = int(row.get("decisions") or 0)
        ne = float(row.get("ne") or 0.0)
        success = float(row.get("success") or 0.0)
        if success < 0.5 or ne > 3.0 or not keep_episode(steps=steps, decisions=decisions):
            found.add((str(row["scene_id"]), int(row["episode_id"])))
    return found


def load_rejected(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {line.strip().removesuffix(".jpg") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _read_lines(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _hardlink(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    os.link(source, dest)


def merge(output: Path, rejected_path: Path, eval_progress: Path | None = None) -> dict[str, Any]:
    rejected = load_rejected(rejected_path)
    long_eval = eval_drop_keys(eval_progress) if eval_progress is not None else set()
    stats: dict[str, Any] = {}
    pool: list[dict[str, Any]] = []
    dest = output / "sft.jsonl"
    kept_rows: list[str] = []

    for rank in (0, 1, 2):
        log_path = output / f"train-rank{rank}.log"
        episodes = parse_train_log(log_path.read_text(encoding="utf-8"), rank) if log_path.is_file() else []
        done = _read_lines(output / "train" / f"shard-{rank}" / "done.txt")
        dropped = {"episodes": 0, "decisions": 0}
        kept_spans: list[tuple[int, int]] = []
        for index, episode in enumerate(episodes):
            count = episode["end"] - episode["start"]
            if keep_episode(steps=episode["steps"], decisions=episode["decisions"]):
                kept_spans.append((episode["start"], episode["end"]))
                if index < len(done):
                    scene, episode_id = scene_episode(done[index])
                    pool.append(_pool_row(scene, episode_id, "train"))
            else:
                dropped["episodes"] += 1
                dropped["decisions"] += count
        rows = _read_lines(output / "train" / f"shard-{rank}" / "train.jsonl")
        for line in rows:
            row = json.loads(line)
            sample_id = str(row["id"])
            if sample_id in rejected:
                dropped["decisions"] += 1
                continue
            index = int(sample_id.rsplit("_", 1)[-1])
            if any(start <= index < end for start, end in kept_spans):
                kept_rows.append(line)
        stats[f"train_rank{rank}"] = {
            "episodes": len(episodes),
            "dropped_episodes": dropped["episodes"],
            "dropped_decisions": dropped["decisions"],
        }

    for split in ("val_seen", "val_unseen"):
        meta: dict[str, dict[str, int]] = {}
        for path in sorted(output.glob(f"{split}/shard-*/{split}.jsonl")):
            pass
        for log_path in sorted(output.glob("*.log")):
            if log_path.name.startswith("train-"):
                continue
            meta.update(parse_val_log(log_path.read_text(encoding="utf-8", errors="replace")))
        groups: dict[str, list[str]] = {}
        for path in sorted((output / split).glob(f"shard-*/{split}.jsonl")):
            for line in _read_lines(path):
                row = json.loads(line)
                key = val_episode_key(str(row["id"]))
                if key is None:
                    continue
                groups.setdefault(key, []).append(line)
        dropped = {"episodes": 0, "decisions": 0}
        serial = 0
        images = output / "images"
        for key in sorted(groups):
            lines = groups[key]
            record = meta.get(key[len(split) + 1 :])
            decisions = len(lines)
            steps = int(record["steps"]) if record else decisions
            if record is None and not keep_episode(steps=1 if decisions <= 1 else 2, decisions=decisions):
                dropped["episodes"] += 1
                dropped["decisions"] += decisions
                continue
            if record is not None and not keep_episode(steps=steps, decisions=int(record["decisions"])):
                dropped["episodes"] += 1
                dropped["decisions"] += decisions
                continue
            scene, episode_id = scene_episode(key[len(split) + 1 :])
            if split == "val_unseen" and (scene, episode_id) in long_eval:
                dropped["episodes"] += 1
                dropped["decisions"] += decisions
                continue
            pool.append(_pool_row(scene, episode_id, split))
            for line in lines:
                row = json.loads(line)
                if str(row["id"]) in rejected:
                    dropped["decisions"] += 1
                    continue
                sample_id = f"{split}_{serial:07d}"
                serial += 1
                source = Path(row["images"][0])
                linked = images / f"{sample_id}.jpg"
                if source.is_file():
                    _hardlink(source, linked)
                row["id"] = sample_id
                row["images"] = [str(linked.resolve())]
                kept_rows.append(json.dumps(row, ensure_ascii=False))
        stats[split] = {
            "episodes": len(groups),
            "dropped_episodes": dropped["episodes"],
            "dropped_decisions": dropped["decisions"],
            "kept_samples": serial,
        }

    stop = 0
    done = 0
    for line in kept_rows:
        row = json.loads(line)
        targets = row.get("targets") or {}
        if targets.get("waypoint", {}).get("label") == "stop":
            stop += 1
        if targets.get("clause", {}).get("label") == "done":
            done += 1
    total = len(kept_rows)
    stats["samples"] = total
    stats["stop_ratio"] = stop / total if total else 0.0
    stats["clause_done_ratio"] = done / total if total else 0.0
    stats["pool"] = len(pool)
    dest.write_text(("\n".join(kept_rows) + "\n") if kept_rows else "", encoding="utf-8")
    (output / "sft_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "rl_pool.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pool),
        encoding="utf-8",
    )
    return stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="清洗并合并 DAgger JSONL")
    parser.add_argument("--output", required=True)
    parser.add_argument("--rejected", default="")
    parser.add_argument("--eval-progress", default="")
    args = parser.parse_args(argv)
    output = Path(args.output)
    rejected = Path(args.rejected) if args.rejected else output / "review" / "rejected.txt"
    eval_progress = Path(args.eval_progress) if args.eval_progress else None
    stats = merge(output, rejected, eval_progress)
    print(json.dumps({"samples": stats["samples"], "pool": stats["pool"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
