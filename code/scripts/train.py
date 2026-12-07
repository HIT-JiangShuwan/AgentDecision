"""训练 Jev-Lite：SFT（主模型 + 测地标签消融模型）与 DAPO 强化学习。

用法::

    python scripts/train.py            # 完整规模
    python scripts/train.py --quick    # 快速模式

输出：
* ``_work/engine/model_sft.npz`` / ``model_dapo.npz`` / ``model_geo.npz``
* ``03_数据/tables/engine_train.csv``（训练集构成 + SFT/DAPO 曲线）
* ``_work/engine/train_summary.json``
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
from navchoice.dataset import (  # noqa: E402
    build_train_pairs,
    read_episodes_jsonl,
    read_pairs_jsonl,
)
from navchoice.policies import rollout_group  # noqa: E402
from navchoice.scenes import build_all_scenes  # noqa: E402
from navchoice.train_loop import dapo_train, sft_loss, sft_train  # noqa: E402


def _write_train_table(rows: list[dict], path: Path) -> None:
    """写 ``engine_train.csv``（长表：section/step/ce/acc/done_acc/reward/key/value）。"""
    df = pd.DataFrame(rows, columns=["section", "step", "ce", "acc", "done_acc",
                                     "reward", "key", "value"])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8", float_format="%.5f")


def main(argv: list[str] | None = None) -> dict[str, float | int]:
    """训练全部模型并返回摘要。"""
    parser = argparse.ArgumentParser(description="训练 Jev-Lite（SFT + DAPO）")
    parser.add_argument("--quick", action="store_true", help="快速模式")
    parser.add_argument("--verbose", action="store_true", help="打印训练曲线")
    args = parser.parse_args(argv)
    cfg = default_config().scaled_quick() if args.quick else default_config()
    dirs = output_dirs(args.quick)
    t0 = time.perf_counter()

    scenes = build_all_scenes(cfg)
    train_pairs_raw = read_pairs_jsonl(dirs["sim"] / "hop_pairs_train.jsonl")
    val_pairs_raw = read_pairs_jsonl(dirs["engine"] / "val_seen_pairs.jsonl")
    geo_pairs_raw = read_pairs_jsonl(dirs["engine"] / "geodesic_label_pairs.jsonl")
    train_eps = read_episodes_jsonl(dirs["sim"] / "episodes_train.jsonl")
    print(f"[train] 训练对 {len(train_pairs_raw)} / val-seen 对 {len(val_pairs_raw)} "
          f"/ 测地标签对 {len(geo_pairs_raw)} / 训练情节 {len(train_eps)}")

    X_tr = build_train_pairs(train_pairs_raw, scenes, cfg)
    X_va = build_train_pairs(val_pairs_raw, scenes, cfg)
    X_geo = build_train_pairs(geo_pairs_raw, scenes, cfg)
    if not X_tr or not X_va:
        raise RuntimeError("训练/验证样本为空，请先运行 make_dataset.py")
    print(f"[train] 特征维度：选项 {X_tr[0].opt_mat.shape[1]}，完成分类 {X_tr[0].done_vec.size}")

    model_sft, sft_logs = sft_train(X_tr, X_va, cfg, verbose=args.verbose)
    if model_sft.n_params > cfg.jev.param_limit:
        raise RuntimeError(f"参数量 {model_sft.n_params} 超过限制 {cfg.jev.param_limit}")
    sft_train_ce, sft_train_acc, sft_train_done = sft_loss(model_sft, X_tr, cfg.jev.l2)
    sft_val_ce, sft_val_acc, sft_val_done = sft_loss(model_sft, X_va, cfg.jev.l2)
    print(f"[train] SFT: 训练 acc {sft_train_acc:.3f} / val-seen next-hop acc "
          f"{sft_val_acc:.3f} / done acc {sft_val_done:.3f} / 阈值 "
          f"{model_sft.done_threshold:.2f} / 参数 {model_sft.n_params}")

    model_geo, geo_logs = sft_train(X_geo, X_va, cfg, seed=cfg.seed + 7, verbose=False)
    _, geo_val_acc, geo_done = sft_loss(model_geo, X_va, cfg.jev.l2)
    print(f"[train] 测地标签消融模型: val-seen next-hop acc {geo_val_acc:.3f} / done {geo_done:.3f}")

    scene_by_id = {s.scene_id: s for s in scenes}
    if train_eps:
        model_dapo, dapo_logs = dapo_train(
            model_sft,
            lambda r, m: rollout_group(scene_by_id, train_eps, cfg, m, r, seed=cfg.seed + 31),
            cfg,
            verbose=args.verbose,
        )
    else:
        model_dapo, dapo_logs = model_sft, []
    final_reward = float(np.mean([log.reward for log in dapo_logs[-5:]])) if dapo_logs else 0.0
    print(f"[train] DAPO: {len(dapo_logs)} 轮，最近 5 轮平均奖励 {final_reward:.3f}")

    for name, model in (("model_sft", model_sft), ("model_dapo", model_dapo),
                        ("model_geo", model_geo)):
        model.save(dirs["engine"] / f"{name}.npz")

    # ---- engine_train.csv ----
    stats_path = dirs["engine"] / "dataset_stats.json"
    composition = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    rows: list[dict] = []
    for key, value in composition.items():
        rows.append({"section": "composition", "step": np.nan, "ce": np.nan, "acc": np.nan,
                     "done_acc": np.nan, "reward": np.nan, "key": key, "value": float(value)})
    for log in sft_logs:
        rows.append({"section": log.split, "step": log.step, "ce": log.ce, "acc": log.acc,
                     "done_acc": log.done_acc, "reward": np.nan, "key": "", "value": np.nan})
    for log in dapo_logs:
        rows.append({"section": "dapo", "step": log.step, "ce": np.nan, "acc": log.acc,
                     "done_acc": log.done_acc, "reward": log.reward, "key": "", "value": np.nan})
    _write_train_table(rows, dirs["tables"] / "engine_train.csv")

    summary = {
        "n_params_opt": int(model_sft.w_opt.size),
        "n_params_done": int(model_sft.w_done.size),
        "n_params_total": int(model_sft.n_params),
        "sft_train_acc": round(float(sft_train_acc), 4),
        "sft_val_next_hop_acc": round(float(sft_val_acc), 4),
        "sft_val_done_acc": round(float(sft_val_done), 4),
        "done_threshold": round(float(model_sft.done_threshold), 3),
        "geo_val_next_hop_acc": round(float(geo_val_acc), 4),
        "n_train_pairs": len(X_tr),
        "n_val_pairs": len(X_va),
        "n_dapo_rounds": len(dapo_logs),
        "dapo_final_reward": round(final_reward, 4),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }
    (dirs["engine"] / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"[train] 完成：参数量 {model_sft.n_params}，用时 {summary['train_seconds']}s")
    return summary


if __name__ == "__main__":
    main()
