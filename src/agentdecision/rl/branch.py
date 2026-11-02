"""状态级组优势：同一锚点的分支互相当基线，不除标准差。"""

from __future__ import annotations

import math
from typing import Any

MAX_DECISIONS = 120
ANCHORS_PER_EPISODE = 4
GROUP = 4
ANCHOR_TEMPERATURE = 1.0
CONTINUATION_TEMPERATURE = 0.5

def split_quota(limit: int, weights: tuple[tuple[str, float], ...]) -> dict[str, int]:
    """按权重把 limit 分成整数份额，余数分给小数部分最大的 split。"""

    raw = [(name, limit * weight) for name, weight in weights]
    counts = {name: int(math.floor(value)) for name, value in raw}
    leftover = limit - sum(counts.values())
    order = sorted(range(len(raw)), key=lambda index: raw[index][1] - math.floor(raw[index][1]), reverse=True)
    for index in order[:leftover]:
        counts[raw[index][0]] += 1
    return counts


def anchor_score(row: dict[str, Any]) -> int:
    score = 0
    if row.get("stop"):
        score += 3
    if float(row.get("geo_m", 1e9)) <= 5.0:
        score += 2
    if float(row.get("gap", 1.0)) < 0.2:
        score += 2
    return score


def select_anchors(rows: list[dict[str, Any]], k: int = ANCHORS_PER_EPISODE) -> list[int]:
    if not rows:
        return []
    order = sorted(range(len(rows)), key=lambda index: (-anchor_score(rows[index]), index))
    return sorted(order[: min(k, len(rows))])


def group_advantages(rewards: list[float]) -> list[float] | None:
    if len(rewards) < 2:
        return None
    mean = sum(rewards) / len(rewards)
    if max(rewards) - min(rewards) < 1e-8:
        return None
    return [reward - mean for reward in rewards]


def assign_workers(rows: list[dict[str, Any]], workers: int) -> list[list[dict[str, Any]]]:
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(max(1, workers))]
    for index, row in enumerate(rows):
        buckets[index % len(buckets)].append(row)
    for bucket in buckets:
        bucket.sort(key=lambda item: (str(item.get("dataset") or ""), str(item.get("split") or ""), str(item["scene_id"]), int(item["episode_id"])))
    return buckets
