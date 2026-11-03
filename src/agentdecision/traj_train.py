"""训练 ERP 轨迹提案头：锚点交叉熵 + 终点 Huber + 可选碰撞 hinge。

不加载、不更新 Jev / Intern-Decision / CWP 权重。没有 Habitat 闭环。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .traj_data import (
    TrajExample,
    examples_from_gt,
    existing_vlnce_train_files,
    panovln_gt_candidates,
    read_jsonl,
    write_synthetic,
)
from .traj_eval_geo import geometric_rows, summarize
from .traj_lattice import (
    KAPPAS,
    LENGTHS,
    Anchor,
    anchor_collision_vector,
    build_anchors,
    oracle_anchor,
    path_deviation,
    propose_lattice,
    propose_scored,
    residual_target,
)
from .traj_map import depth_to_ego_map, rasterize_clearance
from .traj_schema import (
    DEFAULT_K,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    MAP_HEIGHT,
    MAP_WIDTH,
)


def train_and_eval(
    examples: Sequence[TrajExample],
    output: Path,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    k: int,
    seed: int,
    device: str,
) -> dict[str, Any]:
    trainable = [example for example in examples if example.rgb is not None]
    if not trainable:
        raise ValueError("没有带 RGB 的样本，不能更新提案网络")
    examples = trainable
    set_seed(seed)
    dev = _device(device)
    anchors = build_anchors()
    train_examples = [example for example in examples if not example.holdout]
    holdout_examples = [example for example in examples if example.holdout]
    if not train_examples:
        raise ValueError("训练集为空")
    # 几何模式不会走到这里。Habitat 解释器往往没有 torch，仍要能跑栅格基线。
    import torch
    from .traj_net import TrajProposerNet

    model = TrajProposerNet(len(anchors)).to(dev)
    train_rows = [_featurize(example, anchors) for example in train_examples]
    curve = _fit(model, train_rows, epochs=epochs, batch_size=batch_size, lr=lr, device=dev)
    train_metrics = _eval_net(train_examples, model, anchors, k, dev)
    holdout_metrics = _eval_net(holdout_examples, model, anchors, k, dev) if holdout_examples else None
    primary = holdout_metrics or train_metrics
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "num_anchors": len(anchors),
            "kappas": list(KAPPAS),
            "lengths": list(LENGTHS),
            "input_height": INPUT_HEIGHT,
            "input_width": INPUT_WIDTH,
        },
        output / "proposer.pt",
    )
    metrics = {
        "role": "traj_proposer_smoke" if examples[0].source == "synthetic_probe" else "traj_proposer_train",
        "net_trained": True,
        "habitat_closed_loop": False,
        "claimed_habitat_sr": False,
        "split": "train",
        "eval_protocol": "holdout_train_scenes" if holdout_metrics else "train_resample",
        "instruction_in_proposer": False,
        "k": k,
        "epochs": epochs,
        "seed": seed,
        "device": str(dev),
        "num_train": len(train_examples),
        "num_holdout": len(holdout_examples),
        "num_anchors": len(anchors),
        "train_loss": curve[-1],
        "train_loss_curve": curve,
        "oracle_pick_accuracy": primary["oracle_pick_accuracy"],
        "endpoint_l2_net": primary["endpoint_l2_net"],
        "endpoint_l2_lattice": primary["endpoint_l2_lattice"],
        "endpoint_l2_oracle": primary["endpoint_l2_oracle"],
        "coverage_at_1m": primary["coverage_at_1m"],
        "coverage_at_1m_lattice": primary["coverage_at_1m_lattice"],
        "coverage_at_0_3m": primary["coverage_at_0_3m_net"],
        "coverage_at_0_3m_lattice": primary["coverage_at_0_3m_lattice"],
        "empty_candidate_rate": primary["empty_candidate_rate"],
        "empty_candidate_rate_lattice": primary["empty_candidate_rate_lattice"],
        "min_clearance_mean": primary["min_clearance_mean"],
        "train_eval": train_metrics,
        "holdout_eval": holdout_metrics,
        "source": examples[0].source,
        "note": (
            "合成探针把专家局部轨迹画进 RGB，用来打通训练环，不是 Matterport 全景，"
            "也不能当成导航 SR。顶层几何数字来自 train 场景 holdout，不是 val_unseen。"
            if examples[0].source == "synthetic_probe"
            else "顶层几何数字来自 train 内 holdout。没有 Habitat 闭环 SR。"
        ),
    }
    _write_metrics(output / "metrics.json", metrics)
    return metrics


def geometric_only(examples: Sequence[TrajExample], output: Path, *, k: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    anchors = build_anchors()
    report = summarize(geometric_rows(examples, anchors, k))
    metrics = {
        "role": "lattice_geometry_only",
        "net_trained": False,
        "habitat_closed_loop": False,
        "claimed_habitat_sr": False,
        "split": "train",
        "k": k,
        "train_loss": None,
        "oracle_pick_accuracy": None,
        "endpoint_l2_net": None,
        "endpoint_l2_lattice": report["endpoint_l2_lattice"],
        "endpoint_l2_oracle": report["endpoint_l2_oracle"],
        "coverage_at_1m": report["coverage_at_1m"],
        "empty_candidate_rate": report["empty_candidate_rate"],
        "min_clearance_mean": report["min_clearance_mean"],
        "note": "只有专家路径、没有对齐的 ERP 图像，因此只跑了曲率栅格基线，没有更新网络。",
        **(extra or {}),
        "geometry": report,
    }
    _write_metrics(output / "metrics.json", metrics)
    return metrics


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = _parse(argv)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "smoke":
        jsonl = write_synthetic(output / "data", limit=args.limit, seed=args.seed)
        examples = read_jsonl(jsonl)
        return train_and_eval(
            examples,
            output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            k=args.k,
            seed=args.seed,
            device=args.device,
        )
    if args.mode == "jsonl":
        if not args.jsonl:
            raise SystemExit("jsonl 模式需要 --jsonl")
        examples = read_jsonl(args.jsonl)
        if all(example.rgb is None for example in examples):
            return geometric_only(examples, output, k=args.k, extra={"jsonl": args.jsonl})
        return train_and_eval(
            examples,
            output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            k=args.k,
            seed=args.seed,
            device=args.device,
        )
    if args.mode == "geo":
        if not args.gt_json:
            raise SystemExit("geo 模式需要 --gt-json")
        examples, stats = examples_from_gt(
            args.gt_json,
            dataset=args.dataset,
            split="train",
            limit_episodes=args.limit,
            seed=args.seed,
        )
        return geometric_only(
            examples,
            output,
            k=args.k,
            extra={"dataset": args.dataset, "gt_json": str(args.gt_json), "gt_stats": stats},
        )
    if args.mode == "vlnce":
        return _run_vlnce(args, output)
    raise SystemExit(f"未知模式 {args.mode}")


def _run_vlnce(args, output: Path) -> dict[str, Any]:
    files = existing_vlnce_train_files(args.vlnce_root)
    panovln = next((path for path in panovln_gt_candidates(args.panovln_root) if path.is_file()), None)
    if args.gt_json:
        files = [(args.dataset, Path(args.gt_json))]
    if not files and panovln is None:
        from .traj_data import vlnce_gt_path

        expected = [
            str(vlnce_gt_path("r2r", "train", args.vlnce_root)),
            str(vlnce_gt_path("rxr", "train", args.vlnce_root)),
        ]
        expected.extend(str(path) for path in panovln_gt_candidates(args.panovln_root))
        raise SystemExit(
            "没有找到 train 标注。设置 VLNCE_DATA_ROOT / PANOVLN_DATA_ROOT，或改跑 MODE=smoke。\n"
            + "\n".join(expected)
        )
    grouped: list[TrajExample] = []
    stats = []
    for dataset, path in files:
        part, part_stats = examples_from_gt(
            path,
            dataset=dataset,
            split="train",
            limit_episodes=args.limit,
            seed=args.seed,
        )
        grouped.extend(part)
        stats.append({"dataset": dataset, "path": str(path), **part_stats})
    if not files and panovln is not None:
        part, part_stats = examples_from_gt(
            panovln,
            dataset="panovln",
            split="train",
            limit_episodes=args.limit,
            seed=args.seed,
        )
        grouped.extend(part)
        stats.append({"dataset": "panovln", "path": str(panovln), **part_stats})
    if not grouped:
        raise SystemExit("标注里没有可用的 train 局部轨迹")
    # 这些导出只有路径，没有对齐全景。不要用全零图像去更新网络。
    return geometric_only(grouped, output, k=args.k, extra={"datasets": stats, "images": "absent"})


def _fit(model, rows, *, epochs: int, batch_size: int, lr: float, device) -> list[float]:
    import torch
    from .traj_net import proposer_loss

    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    curve = []
    for epoch in range(epochs):
        order = torch.randperm(len(rows)).tolist()
        losses = []
        for start in range(0, len(order), batch_size):
            chosen = order[start : start + batch_size]
            rgb = torch.stack([rows[index]["rgb"] for index in chosen]).to(device)
            bev = torch.stack([rows[index]["bev"] for index in chosen]).to(device)
            oracle = torch.tensor([rows[index]["oracle"] for index in chosen], dtype=torch.long, device=device)
            target = torch.stack([rows[index]["residual"] for index in chosen]).to(device)
            collision = torch.stack([rows[index]["collision"] for index in chosen]).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, residual = model(rgb, bev)
            loss, parts = proposer_loss(logits, residual, oracle, target, collision)
            if not math.isfinite(parts["loss"]):
                raise RuntimeError("loss 非有限值")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(parts["loss"])
        mean = float(sum(losses) / len(losses))
        curve.append(round(mean, 6))
        print(f"epoch {epoch + 1}/{epochs} train_loss {mean:.4f}", flush=True)
    return curve


def _eval_net(examples, model, anchors: Sequence[Anchor], k: int, device) -> dict[str, Any]:
    import torch

    if not examples:
        raise ValueError("评测样本为空")
    model.eval()
    features = [_featurize(example, anchors) for example in examples]
    logits_chunks = []
    residual_chunks = []
    batch = 16
    with torch.no_grad():
        for start in range(0, len(features), batch):
            chunk = features[start : start + batch]
            rgb = torch.stack([item["rgb"] for item in chunk]).to(device)
            bev = torch.stack([item["bev"] for item in chunk]).to(device)
            logits, residual = model(rgb, bev)
            logits_chunks.append(logits.cpu())
            residual_chunks.append(residual.cpu())
    logits = torch.cat(logits_chunks)
    residual = torch.cat(residual_chunks)
    rows = []
    for index, example in enumerate(examples):
        ego = depth_to_ego_map(example.depth) if example.depth is not None else None
        scores = logits[index].tolist()
        residuals = [tuple(float(value) for value in residual[index, anchor_index].tolist()) for anchor_index in range(len(anchors))]
        net_cands = propose_scored(anchors, scores, residuals, ego, k)
        lattice_cands = propose_lattice(anchors, ego, k)
        oracle_index = int(features[index]["oracle"])
        pred_index = int(max(range(len(scores)), key=lambda item: scores[item]))
        _cost, oracle_endpoint, _mean = path_deviation(example.gt_pts, anchors[oracle_index].pts)
        rows.append({
            "oracle_hit": pred_index == oracle_index,
            "net_endpoint": None if not net_cands else path_deviation(example.gt_pts, net_cands[0].pts)[1],
            "lattice_endpoint": None if not lattice_cands else path_deviation(example.gt_pts, lattice_cands[0].pts)[1],
            "oracle_endpoint": oracle_endpoint,
            "lattice_deviation": None if not lattice_cands else path_deviation(example.gt_pts, lattice_cands[0].pts)[2],
            "oracle_deviation": _mean,
            "net_covered": _any_within(net_cands, example.gt_pts, 1.0),
            "lattice_covered": _any_within(lattice_cands, example.gt_pts, 1.0),
            "net_covered_03": _any_within(net_cands, example.gt_pts, 0.3),
            "lattice_covered_03": _any_within(lattice_cands, example.gt_pts, 0.3),
            "net_empty": len(net_cands) == 0,
            "lattice_empty": len(lattice_cands) == 0,
            "clearances": [item.clearance_min for item in net_cands],
            "emitted": len(net_cands),
        })
    # 再确认一次标签确实来自几何 oracle，而不是文件里的锚点 id。
    for example, feature in zip(examples, features):
        check, _cost = oracle_anchor(example.gt_pts, anchors)
        if check != int(feature["oracle"]):
            raise RuntimeError("oracle 不一致")
    return summarize(rows)


def _featurize(example: TrajExample, anchors: Sequence[Anchor]) -> dict[str, Any]:
    import torch
    from .traj_net import stack_observation

    if example.rgb is None:
        raise ValueError("featurize 需要 rgb")
    rgb = stack_observation(example.rgb, example.depth)
    ego = depth_to_ego_map(example.depth) if example.depth is not None else None
    bev_np = rasterize_clearance(ego, MAP_HEIGHT, MAP_WIDTH)
    bev = torch.from_numpy(np.ascontiguousarray(bev_np)).unsqueeze(0)
    oracle_index, _cost = oracle_anchor(example.gt_pts, anchors)
    anchor = anchors[oracle_index]
    dx, dy = residual_target(example.gt_pts, anchor)
    return {
        "rgb": rgb,
        "bev": bev,
        "oracle": oracle_index,
        "residual": torch.tensor([dx, dy], dtype=torch.float32),
        "collision": torch.tensor(anchor_collision_vector(anchors, ego), dtype=torch.float32),
    }


def _any_within(candidates, gt, threshold: float) -> bool:
    return any(path_deviation(gt, candidate.pts)[1] <= threshold for candidate in candidates)


def _write_metrics(path: Path, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "metrics": str(path),
        "train_loss": metrics.get("train_loss"),
        "oracle_pick_accuracy": metrics.get("oracle_pick_accuracy"),
        "endpoint_l2_net": metrics.get("endpoint_l2_net"),
        "endpoint_l2_lattice": metrics.get("endpoint_l2_lattice"),
        "empty_candidate_rate": metrics.get("empty_candidate_rate"),
        "net_trained": metrics.get("net_trained"),
    }, ensure_ascii=False), flush=True)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _device(name: str):
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练或评估 ERP 短轨迹提案头")
    parser.add_argument("--mode", choices=("smoke", "jsonl", "vlnce", "geo"), default="smoke")
    parser.add_argument("--output", default="outputs/traj_proposer/smoke")
    parser.add_argument("--jsonl", default=None)
    parser.add_argument("--gt-json", default=None)
    parser.add_argument("--dataset", default="r2r")
    parser.add_argument("--vlnce-root", default=os.environ.get("VLNCE_DATA_ROOT"))
    parser.add_argument("--panovln-root", default=os.environ.get("PANOVLN_DATA_ROOT"))
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    run(argv)


if __name__ == "__main__":
    main()
