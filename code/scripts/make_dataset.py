"""生成 PolarNav-Sim 场景、情节、A* 标注与 hop 图文对（数据构建入口）。

用法::

    python scripts/make_dataset.py            # 完整规模（24 场景 / 300 训练情节）
    python scripts/make_dataset.py --quick    # 快速模式（输出到 _work/engine/quick/）

输出（完整模式）：
* ``03_数据/processed/sim/scenes.json``
* ``03_数据/processed/sim/episodes_train.jsonl``
* ``03_数据/processed/sim/episodes_val_unseen.jsonl``
* ``03_数据/processed/sim/hop_pairs_train.jsonl``
* ``03_数据/processed/sim/hop_pairs_sample.jsonl``
辅助（不提交）：``_work/engine/{episodes_val_seen.jsonl,val_seen_pairs.jsonl,
geodesic_label_pairs.jsonl,dataset_stats.json}``。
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

from navchoice.config import default_config, output_dirs  # noqa: E402
from navchoice.dataset import (  # noqa: E402
    make_labeled_episodes,
    write_episodes_jsonl,
    write_pairs_jsonl,
    write_scenes_json,
)
from navchoice.episodes import sample_episodes  # noqa: E402
from navchoice.scenes import build_all_scenes  # noqa: E402


def _stats(
    scenes,
    train_eps,
    train_pairs,
    geo_pairs,
    val_eps,
    val_pairs,
    val_unseen,
) -> dict[str, float | int]:
    """汇总数据集构成统计（供 engine_train.csv 与附图使用）。"""
    labels = [int(p["label"]) for p in train_pairs]
    label_types: dict[str, int] = {}
    for p in train_pairs:
        label_types[str(p["label_type"])] = label_types.get(str(p["label_type"]), 0) + 1
    geo_types: dict[str, int] = {}
    for p in geo_pairs:
        geo_types[str(p["label_type"])] = geo_types.get(str(p["label_type"]), 0) + 1
    clause_counts = [len(ep.clauses) for ep in train_eps]
    hops = [ep.n_hops for ep in train_eps]
    routes = [ep.route_length_m for ep in train_eps]
    return {
        "n_scenes": len(scenes),
        "n_train_scenes": sum(1 for s in scenes if s.split == "train"),
        "n_val_seen_scenes": sum(1 for s in scenes if s.split == "val_seen"),
        "n_val_unseen_scenes": sum(1 for s in scenes if s.split == "val_unseen"),
        "n_train_episodes": len(train_eps),
        "n_train_pairs": len(train_pairs),
        "n_geodesic_pairs": len(geo_pairs),
        "n_val_seen_episodes": len(val_eps),
        "n_val_seen_pairs": len(val_pairs),
        "n_val_unseen_episodes": len(val_unseen),
        "mean_clauses": round(float(np.mean(clause_counts)) if clause_counts else 0.0, 3),
        "mean_astar_hops": round(float(np.mean(hops)) if hops else 0.0, 3),
        "mean_route_m": round(float(np.mean(routes)) if routes else 0.0, 3),
        "n_stop_labels": int(label_types.get("stop", 0)),
        "n_waypoint_labels": int(label_types.get("waypoint", 0)),
        "n_geodesic_labels": int(geo_types.get("geodesic", 0)),
        "n_geodesic_stop_labels": int(geo_types.get("stop", 0)),
        "n_label_total": len(labels),
    }


def main(argv: list[str] | None = None) -> dict[str, float | int]:
    """构建数据集并返回统计字典。"""
    parser = argparse.ArgumentParser(description="生成 PolarNav-Sim 数据集")
    parser.add_argument("--quick", action="store_true", help="快速模式（≤2 min 全流程）")
    parser.add_argument("--verbose", action="store_true", help="输出更多日志")
    args = parser.parse_args(argv)

    cfg = default_config().scaled_quick() if args.quick else default_config()
    dirs = output_dirs(args.quick)
    t0 = time.perf_counter()
    scenes = build_all_scenes(cfg)
    write_scenes_json(scenes, dirs["sim"] / "scenes.json")
    print(f"[make_dataset] 场景 {len(scenes)} 个（12 train / 6 val-seen / 6 val-unseen）")
    if args.verbose:
        for sc in scenes:
            print(f"  scene {sc.scene_id:2d} {sc.split:10s} {sc.width_m:.0f}x{sc.height_m:.0f} "
                  f"rooms={len(sc.rooms)} free={sc.free_cells.shape[0]}")

    train_eps, train_pairs, geo_pairs = make_labeled_episodes(
        scenes, cfg, "train", cfg.data.n_train_episodes, seed_offset=11, verbose=args.verbose
    )
    val_eps, val_pairs, _ = make_labeled_episodes(
        scenes, cfg, "val_seen", cfg.data.n_val_seen_episodes, seed_offset=29,
        verbose=args.verbose,
    )
    val_unseen = sample_episodes(
        scenes, "val_unseen", cfg.data.n_val_unseen_episodes, cfg, seed_offset=47
    )
    if len(train_eps) < cfg.data.n_train_episodes:
        print(f"[make_dataset] 警告：训练情节 {len(train_eps)} < 目标 "
              f"{cfg.data.n_train_episodes}（A* 标注失败较多）")

    write_episodes_jsonl(train_eps, dirs["sim"] / "episodes_train.jsonl")
    write_episodes_jsonl(val_unseen, dirs["sim"] / "episodes_val_unseen.jsonl")
    write_episodes_jsonl(val_eps, dirs["engine"] / "episodes_val_seen.jsonl")
    write_pairs_jsonl(train_pairs, dirs["sim"] / "hop_pairs_train.jsonl")
    write_pairs_jsonl(geo_pairs, dirs["engine"] / "geodesic_label_pairs.jsonl")
    write_pairs_jsonl(val_pairs, dirs["engine"] / "val_seen_pairs.jsonl")
    rng = np.random.default_rng(cfg.seed + 555)
    n_sample = min(cfg.data.n_sample_pairs, len(train_pairs))
    sample_idx = sorted(rng.choice(len(train_pairs), size=n_sample, replace=False).tolist())
    write_pairs_jsonl(
        [train_pairs[i] for i in sample_idx], dirs["sim"] / "hop_pairs_sample.jsonl"
    )
    stats = _stats(scenes, train_eps, train_pairs, geo_pairs, val_eps, val_pairs, val_unseen)
    (dirs["engine"] / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    dt = time.perf_counter() - t0
    print(
        f"[make_dataset] 训练情节 {stats['n_train_episodes']} / hop 对 {stats['n_train_pairs']} "
        f"/ 测地标签对 {stats['n_geodesic_pairs']} / val-unseen {stats['n_val_unseen_episodes']} "
        f"/ 平均条款 {stats['mean_clauses']:.2f} / 平均 hop {stats['mean_astar_hops']:.1f} "
        f"/ 用时 {dt:.1f}s"
    )
    return stats


if __name__ == "__main__":
    main()
