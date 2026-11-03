"""局部专家轨迹样本。合成探针一定能跑；R2R/RxR/PanoVLN 只在本地标注存在时导出。

训练池只接受 split=train，并丢掉场景 id 落在 val/ 或 unseen 的条目。
PanoVLN 的 train.json 里混有 HM3D val 场景，这里会剔掉。
指令文本可以出现在原始标注里，但不会写入样本，也不会进提案网络。
"""

from __future__ import annotations

import gzip
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .dagger.expert import cumulative_arc, point_at_arc
from .traj_lattice import Anchor, apply_endpoint_residual, build_anchors, world_to_body, yaws_from_points
from .traj_map import render_box_depth
from .traj_schema import DEFAULT_HORIZON_M, INPUT_HEIGHT, INPUT_WIDTH, POINT_DS_M

VLNCE_ROOT_DEFAULT = "/data/yinxin/VLN-CE/data/datasets"
PANOVLN_ROOT_DEFAULT = "/data/yinxin/PanoVLN"
R2R_GT = "R2R_VLNCE_v1-3_preprocessed/{split}/{split}_gt.json.gz"
RXR_GT = "RxR_VLNCE_v0/{split}/{split}_guide_gt.json.gz"


@dataclass
class TrajExample:
    sample_id: str
    dataset: str
    split: str
    scene_id: str
    episode_id: str
    step: int
    rgb: np.ndarray | None
    depth: np.ndarray | None
    gt_pts: tuple[tuple[float, float], ...]
    gt_yaw: tuple[float, ...]
    holdout: bool
    source: str


def training_pool_rejection(split: str, scene_id: str | None) -> str | None:
    """返回拒绝原因。None 表示可以进入训练或本轮 train 几何统计。"""

    split_name = (split or "").strip().lower()
    scene = (scene_id or "").replace("\\", "/").lower()
    if "unseen" in split_name or "unseen" in scene:
        return "val_unseen 不能进入训练池"
    if split_name not in {"train", "train_seen"} and not split_name.startswith("train"):
        return f"切分 {split or ''} 不是 train"
    head = scene.split("/", 1)[0] if scene else ""
    if head in {"val", "val_seen", "val_unseen", "test"} or "/val/" in f"/{scene}/":
        return f"场景 {scene_id} 不在 train"
    return None


def assert_trainable(example: TrajExample) -> None:
    reason = training_pool_rejection(example.split, example.scene_id)
    if reason:
        raise ValueError(f"{example.sample_id}: {reason}")


def vlnce_gt_path(dataset: str, split: str = "train", root: str | Path | None = None) -> Path:
    base = Path(root or os.environ.get("VLNCE_DATA_ROOT", VLNCE_ROOT_DEFAULT))
    name = dataset.strip().lower()
    if name == "r2r":
        relative = R2R_GT
    elif name == "rxr":
        relative = RXR_GT
    else:
        raise ValueError(f"未知数据集 {dataset}")
    return base / relative.format(split=split)


def panovln_gt_candidates(root: str | Path | None = None) -> list[Path]:
    base = Path(root or os.environ.get("PANOVLN_DATA_ROOT", PANOVLN_ROOT_DEFAULT))
    return [
        base / "general_vln_dataset" / "panovln" / "train.json.gz",
        base / "data" / "general_vln_dataset" / "panovln" / "train.json.gz",
        base / "general_vln_dataset" / "panovln" / "train.json",
        base / "data" / "general_vln_dataset" / "r2r" / "train" / "train_gt.json.gz",
        base / "data" / "general_vln_dataset" / "rxr" / "train" / "train_guide_gt.json.gz",
    ]


def load_payload(path: str | Path) -> Any:
    file = Path(path)
    if "unseen" in file.as_posix().lower():
        raise ValueError(f"拒绝读取带 unseen 的标注: {file}")
    opener = gzip.open if file.suffix == ".gz" or file.name.endswith(".json.gz") else open
    with opener(file, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def iter_episode_records(payload: Any) -> Iterator[dict[str, Any]]:
    """兼容 VLN-CE `{episode_id: {locations}}` 和 Habitat `{episodes: [{reference_path}]}`。"""

    if isinstance(payload, dict) and isinstance(payload.get("episodes"), list):
        for episode in payload["episodes"]:
            locations = episode.get("reference_path") or episode.get("locations")
            if not locations:
                continue
            yield {
                "episode_id": str(episode.get("episode_id")),
                "scene_id": str(episode.get("scene_id") or ""),
                "locations": locations,
            }
        return
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in {"episodes", "instruction_vocab"} or not isinstance(value, (dict, list)):
                continue
            if isinstance(value, list):
                locations = value
                scene_id = ""
            else:
                locations = value.get("locations") or value.get("reference_path")
                scene_id = str(value.get("scene_id") or "")
            if not locations:
                continue
            yield {"episode_id": str(key), "scene_id": scene_id, "locations": locations}


def heading_at(locations: list, arc: float) -> tuple[float, float, float]:
    total = cumulative_arc(locations)[-1]
    start = point_at_arc(locations, arc)
    ahead = point_at_arc(locations, min(total, arc + 0.15))
    dx = float(ahead[0]) - float(start[0])
    dz = float(ahead[2]) - float(start[2])
    norm = math.hypot(dx, dz)
    if norm < 1e-6:
        return (0.0, 0.0, -1.0)
    return (dx / norm, 0.0, dz / norm)


def local_horizon(
    locations: list,
    arc: float,
    *,
    horizon_m: float = DEFAULT_HORIZON_M,
    ds: float = POINT_DS_M,
) -> tuple[tuple[tuple[float, float], ...], tuple[float, ...]] | None:
    """沿专家折线切一段机体系局部轨迹。起点钉在 (0, 0)。"""

    if len(locations) < 2:
        return None
    total = cumulative_arc(locations)[-1]
    if total < 0.4 or arc >= total - 0.2:
        return None
    position = point_at_arc(locations, arc)
    forward = heading_at(locations, arc)
    pts: list[tuple[float, float]] = []
    distance = 0.0
    while distance <= horizon_m + 1e-9:
        world = point_at_arc(locations, min(total, arc + distance))
        pts.append(world_to_body(position, forward, world))
        if arc + distance >= total - 1e-6:
            break
        distance += ds
    if len(pts) < 2 or math.hypot(pts[-1][0], pts[-1][1]) < 0.2:
        return None
    pts[0] = (0.0, 0.0)
    yaw = yaws_from_points(pts)
    return tuple(pts), yaw


def slice_locations(
    locations: list,
    *,
    horizon_m: float = DEFAULT_HORIZON_M,
    stride_m: float = 1.0,
    ds: float = POINT_DS_M,
    max_samples: int = 4,
) -> list[tuple[tuple[tuple[float, float], ...], tuple[float, ...]]]:
    total = cumulative_arc(locations)[-1] if len(locations) >= 2 else 0.0
    arcs: list[float] = []
    cursor = 0.0
    while cursor < total - 0.25:
        arcs.append(cursor)
        cursor += stride_m
    if len(arcs) > max_samples:
        pick = np.linspace(0, len(arcs) - 1, max_samples).astype(int)
        arcs = [arcs[int(index)] for index in pick]
    sliced = []
    for arc in arcs:
        local = local_horizon(locations, arc, horizon_m=horizon_m, ds=ds)
        if local is not None:
            sliced.append(local)
    return sliced


def examples_from_gt(
    path: str | Path,
    *,
    dataset: str,
    split: str = "train",
    limit_episodes: int = 60,
    seed: int = 0,
    horizon_m: float = DEFAULT_HORIZON_M,
    stride_m: float = 1.0,
    max_per_episode: int = 4,
) -> tuple[list[TrajExample], dict[str, int]]:
    """从专家路径切局部轨迹。没有全景图，rgb/depth 为空，只能做几何基线。"""

    payload = load_payload(path)
    kept: list[dict[str, Any]] = []
    rejected = 0
    seen = 0
    for record in iter_episode_records(payload):
        seen += 1
        scene_id = record["scene_id"] or f"{dataset}-{record['episode_id']}"
        if training_pool_rejection(split, scene_id):
            rejected += 1
            continue
        kept.append({**record, "scene_id": scene_id})
    if limit_episodes and len(kept) > limit_episodes:
        step = max(1, len(kept) // limit_episodes)
        kept = kept[::step][:limit_episodes]
    examples: list[TrajExample] = []
    for record in kept:
        for step, (pts, yaw) in enumerate(
            slice_locations(
                record["locations"],
                horizon_m=horizon_m,
                stride_m=stride_m,
                max_samples=max_per_episode,
            )
        ):
            examples.append(
                TrajExample(
                    sample_id=f"{dataset}-{record['episode_id']}-{step}",
                    dataset=dataset,
                    split=split,
                    scene_id=record["scene_id"],
                    episode_id=str(record["episode_id"]),
                    step=step,
                    rgb=None,
                    depth=None,
                    gt_pts=pts,
                    gt_yaw=yaw,
                    holdout=False,
                    source=dataset,
                )
            )
            assert_trainable(examples[-1])
    stats = {
        "episodes_seen": seen,
        "episodes_rejected": rejected,
        "episodes_used": len(kept),
        "samples": len(examples),
    }
    return examples, stats


def render_probe(gt_pts: tuple[tuple[float, float], ...] | list, height: int = INPUT_HEIGHT, width: int = INPUT_WIDTH) -> np.ndarray:
    """把局部轨迹画进低分辨率 ERP 画布。这是合成探针，不是真实全景。"""

    image = np.full((height, width, 3), 0.07, dtype=np.float32)
    vertical = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    image[:, :, 1] = 0.09
    image[:, :, 2] = 0.06 + 0.07 * vertical
    dense = _dense(gt_pts, 64)
    for x, y in dense:
        row, col = _bev_pixel(x, y, height, width)
        _stamp(image, row, col, 2, (0.96, 0.84, 0.18))
    row, col = _bev_pixel(0.0, 0.0, height, width)
    _stamp(image, row, col, 2, (0.25, 0.72, 1.0))
    return np.clip(image, 0.0, 1.0)


def write_synthetic(directory: str | Path, *, limit: int = 64, seed: int = 0, scenes: int = 8, holdout_scenes: int = 2) -> Path:
    """写出可复现的合成 JSONL。后几个场景标成 train 内 holdout，不是 val_unseen。"""

    if limit < scenes:
        raise ValueError("limit 至少要覆盖每个合成场景一条")
    if not 0 < holdout_scenes < scenes:
        raise ValueError("holdout 场景数必须小于场景数")
    root = Path(directory)
    image_dir = root / "images"
    depth_dir = root / "depth"
    image_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    anchors = build_anchors()
    rng = np.random.default_rng(seed)
    holdout_from = scenes - holdout_scenes
    rows: list[dict[str, Any]] = []
    for index in range(limit):
        scene_index = index % scenes
        anchor = anchors[int(rng.integers(0, len(anchors)))]
        noise = (float(rng.uniform(-0.08, 0.08)), float(rng.uniform(-0.08, 0.08)))
        pts = apply_endpoint_residual(anchor.pts, noise)
        yaw = yaws_from_points(pts)
        rgb = render_probe(pts)
        sample_id = f"synth-{index:04d}"
        image_rel = f"images/{sample_id}.png"
        _save_rgb(image_dir / f"{sample_id}.png", rgb)
        depth_rel = None
        roll = float(rng.random())
        if roll >= 0.25:
            boxes = [] if roll < 0.65 else [_side_box(anchor.kappa)]
            depth = render_box_depth(boxes, height=INPUT_HEIGHT, width=INPUT_WIDTH)
            depth_rel = f"depth/{sample_id}.npy"
            np.save(depth_dir / f"{sample_id}.npy", depth.astype(np.float32))
        row = {
            "id": sample_id,
            "dataset": "synthetic",
            "split": "train",
            "scene_id": f"synth-{scene_index:02d}",
            "episode_id": str(scene_index),
            "step": index // scenes,
            "rgb": image_rel,
            "depth": depth_rel,
            "gt_pts": [[round(x, 4), round(y, 4)] for x, y in pts],
            "gt_yaw": [round(value, 4) for value in yaw],
            "holdout": scene_index >= holdout_from,
            "source": "synthetic_probe",
        }
        if "instruction" in row:
            raise RuntimeError("合成样本不应包含指令")
        rows.append(row)
    path = root / "samples.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def read_jsonl(path: str | Path) -> list[TrajExample]:
    file = Path(path)
    root = file.parent
    examples: list[TrajExample] = []
    for line in file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        if "instruction" in raw:
            raw = {key: value for key, value in raw.items() if key != "instruction"}
        example = TrajExample(
            sample_id=str(raw["id"]),
            dataset=str(raw.get("dataset") or "unknown"),
            split=str(raw.get("split") or "train"),
            scene_id=str(raw.get("scene_id") or ""),
            episode_id=str(raw.get("episode_id") or ""),
            step=int(raw.get("step") or 0),
            rgb=_load_rgb(root, raw.get("rgb")),
            depth=_load_depth(root, raw.get("depth")),
            gt_pts=tuple((float(point[0]), float(point[1])) for point in raw["gt_pts"]),
            gt_yaw=tuple(float(value) for value in raw.get("gt_yaw") or []),
            holdout=bool(raw.get("holdout")),
            source=str(raw.get("source") or raw.get("dataset") or "jsonl"),
        )
        if len(example.gt_yaw) != len(example.gt_pts):
            example = TrajExample(
                sample_id=example.sample_id,
                dataset=example.dataset,
                split=example.split,
                scene_id=example.scene_id,
                episode_id=example.episode_id,
                step=example.step,
                rgb=example.rgb,
                depth=example.depth,
                gt_pts=example.gt_pts,
                gt_yaw=yaws_from_points(example.gt_pts),
                holdout=example.holdout,
                source=example.source,
            )
        assert_trainable(example)
        examples.append(example)
    if not examples:
        raise ValueError(f"JSONL 为空: {file}")
    return examples


def existing_vlnce_train_files(root: str | Path | None = None) -> list[tuple[str, Path]]:
    found = []
    for dataset in ("r2r", "rxr"):
        path = vlnce_gt_path(dataset, "train", root)
        if path.is_file():
            found.append((dataset, path))
    return found


def _side_box(kappa: float) -> tuple[float, float, float, float, float, float]:
    # 障碍放在专家弯道的另一侧，给碰撞 hinge 一个不必挡 oracle 的监督。
    if kappa >= 0:
        return (0.55, 1.15, -0.95, -0.35, 0.2, 1.6)
    return (0.55, 1.15, 0.35, 0.95, 0.2, 1.6)


def _dense(pts, count: int) -> list[tuple[float, float]]:
    from .traj_lattice import resample_polyline

    return resample_polyline(pts, count)


def _bev_pixel(x: float, y: float, height: int, width: int) -> tuple[int, int]:
    x_norm = min(1.0, max(0.0, x / 1.6))
    y_norm = min(1.0, max(0.0, (y + 1.05) / 2.10))
    row = int(round((0.90 - 0.80 * x_norm) * (height - 1)))
    col = int(round(y_norm * (width - 1)))
    return min(height - 1, max(0, row)), min(width - 1, max(0, col))


def _stamp(image: np.ndarray, row: int, col: int, radius: int, color: tuple[float, float, float]) -> None:
    height, width = image.shape[:2]
    row0, row1 = max(0, row - radius), min(height, row + radius + 1)
    col0, col1 = max(0, col - radius), min(width, col + radius + 1)
    image[row0:row1, col0:col1] = color


def _save_rgb(path: Path, rgb: np.ndarray) -> None:
    from PIL import Image

    Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8)).save(path)


def _load_rgb(root: Path, relative: str | None) -> np.ndarray | None:
    if not relative:
        return None
    path = Path(relative)
    if not path.is_file():
        path = root / relative
    if not path.is_file():
        return None
    from PIL import Image

    with Image.open(path) as handle:
        array = np.asarray(handle.convert("RGB"), dtype=np.float32)
    if array.max() > 1.5:
        array = array / 255.0
    return array


def _load_depth(root: Path, relative: str | None) -> np.ndarray | None:
    if not relative:
        return None
    path = Path(relative)
    if not path.is_file():
        path = root / relative
    if not path.is_file():
        return None
    if path.suffix == ".npy":
        array = np.load(path)
    else:
        from PIL import Image

        with Image.open(path) as handle:
            array = np.asarray(handle, dtype=np.float32)
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 3:
        array = array[..., 0]
    return array


def anchor_table() -> list[Anchor]:
    return build_anchors()


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="导出轨迹提案训练 JSONL")
    sub = parser.add_subparsers(dest="command", required=True)
    synthetic = sub.add_parser("synthetic")
    synthetic.add_argument("--output", required=True)
    synthetic.add_argument("--limit", type=int, default=64)
    synthetic.add_argument("--seed", type=int, default=0)
    export = sub.add_parser("export-gt")
    export.add_argument("--gt-json", required=True)
    export.add_argument("--dataset", required=True)
    export.add_argument("--split", default="train")
    export.add_argument("--output", required=True)
    export.add_argument("--limit-episodes", type=int, default=60)
    export.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == "synthetic":
        path = write_synthetic(args.output, limit=args.limit, seed=args.seed)
        print(path)
        return
    examples, stats = examples_from_gt(
        args.gt_json,
        dataset=args.dataset,
        split=args.split,
        limit_episodes=args.limit_episodes,
        seed=args.seed,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for example in examples:
        lines.append(json.dumps({
            "id": example.sample_id,
            "dataset": example.dataset,
            "split": example.split,
            "scene_id": example.scene_id,
            "episode_id": example.episode_id,
            "step": example.step,
            "rgb": None,
            "depth": None,
            "gt_pts": [[round(x, 4), round(y, 4)] for x, y in example.gt_pts],
            "gt_yaw": [round(value, 4) for value in example.gt_yaw],
            "holdout": False,
            "source": example.source,
        }, ensure_ascii=False))
    out.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    print(json.dumps({"jsonl": str(out), **stats}, ensure_ascii=False))


if __name__ == "__main__":
    main()
