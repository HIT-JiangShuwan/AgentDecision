"""2.5D 场景生成：房间-走廊链式布局、语义地标与可通行接近格。

场景以 0.10 m 占用栅格表示：走廊主轴 + 单侧房间 + 门洞 + 地标家具块 + 少量走廊障碍。
语义类别：0=地板、1=墙、2~9=八类地标家具、10=走廊障碍物。地标类别的颜色用于 RGB
渲染，从而让决策模型（Jev）的输入中“看到的地标”与指令中的地标词对应。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import Config, SceneCfg

FLOOR_CLASS: int = 0
WALL_CLASS: int = 1
OBSTACLE_CLASS: int = 10

#: (类别号, 地标名, 房间名, RGB 颜色)
LANDMARK_SPECS: tuple[tuple[int, str, str, tuple[int, int, int]], ...] = (
    (2, "沙发", "客厅", (176, 128, 92)),
    (3, "餐桌", "餐厅", (150, 96, 60)),
    (4, "厨房台面", "厨房", (170, 178, 186)),
    (5, "床", "卧室", (96, 124, 180)),
    (6, "书架", "书房", (110, 88, 60)),
    (7, "衣柜", "衣帽间", (140, 108, 150)),
    (8, "阳台栏", "阳台", (120, 190, 200)),
    (9, "楼梯", "楼梯间", (200, 170, 90)),
)

#: 全部语义类别颜色（供渲染使用）
CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    FLOOR_CLASS: (205, 205, 205),
    WALL_CLASS: (140, 140, 145),
    OBSTACLE_CLASS: (105, 96, 88),
    **{cid: color for cid, _, _, color in LANDMARK_SPECS},
}

#: 类别号 -> 地标名 / 房间名
CLASS_TO_NAME: dict[int, str] = {cid: name for cid, name, _, _ in LANDMARK_SPECS}
CLASS_TO_ROOM: dict[int, str] = {cid: room for cid, _, room, _ in LANDMARK_SPECS}


@dataclass
class Landmark:
    """一个语义地标（家具块）及其可通行接近格。"""

    class_id: int
    name: str
    room_name: str
    room_idx: int
    center: tuple[float, float]
    approach: tuple[float, float]
    rect: tuple[float, float, float, float]  # x0, y0, x1, y1（米）

    def to_dict(self) -> dict[str, Any]:
        """序列化为可写 JSON 的字典。"""
        return {
            "class_id": int(self.class_id),
            "name": self.name,
            "room_name": self.room_name,
            "room_idx": int(self.room_idx),
            "center": [round(self.center[0], 3), round(self.center[1], 3)],
            "approach": [round(self.approach[0], 3), round(self.approach[1], 3)],
            "rect": [round(v, 3) for v in self.rect],
        }


@dataclass
class Room:
    """一个房间：矩形范围、门洞与该房间的地标。"""

    idx: int
    name: str
    rect: tuple[float, float, float, float]  # x0, y0, x1, y1（米）
    opening_x: tuple[float, float]  # 门洞在 x 方向的开口范围
    side: str  # "top" / "bottom"（相对走廊）
    landmark: Landmark | None = None

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典。"""
        return {
            "idx": int(self.idx),
            "name": self.name,
            "rect": [round(v, 3) for v in self.rect],
            "opening_x": [round(v, 3) for v in self.opening_x],
            "side": self.side,
            "landmark": None if self.landmark is None else self.landmark.name,
        }


@dataclass
class Scene:
    """一个 2.5D 仿真场景。"""

    scene_id: int
    split: str
    seed: int
    res: float
    width_m: float
    height_m: float
    occ: np.ndarray
    sem: np.ndarray
    rooms: list[Room]
    landmarks: list[Landmark]
    corridor_rect: tuple[float, float, float, float]
    corridor_center_y: float
    spawn_cells: np.ndarray  # (K, 2) world xy，走廊中轴线附近的自由格
    free_cells: np.ndarray  # (K, 2) world xy，全部自由格格心

    def to_dict(self) -> dict[str, Any]:
        """场景元数据序列化（不包含栅格本体，栅格由 seed 复现）。"""
        return {
            "scene_id": int(self.scene_id),
            "split": self.split,
            "seed": int(self.seed),
            "res": float(self.res),
            "width_m": float(self.width_m),
            "height_m": float(self.height_m),
            "corridor_rect": [round(v, 3) for v in self.corridor_rect],
            "corridor_center_y": round(self.corridor_center_y, 3),
            "n_free_cells": int(self.free_cells.shape[0]),
            "rooms": [room.to_dict() for room in self.rooms],
            "landmarks": [lm.to_dict() for lm in self.landmarks],
        }

    def landmark_by_class(self) -> dict[int, Landmark]:
        """返回 ``类别号 -> 地标`` 映射。"""
        return {lm.class_id: lm for lm in self.landmarks}


def _carve(
    occ: np.ndarray,
    sem: np.ndarray,
    res: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    sem_value: int = FLOOR_CLASS,
) -> None:
    """把世界矩形范围 ``[x0,x1)×[y0,y1)`` 写为自由格（``sem_value=0``）。"""
    h, w = occ.shape
    c0 = max(0, int(np.floor(x0 / res)))
    c1 = min(w - 1, int(np.floor(x1 / res)))
    r0 = max(0, int(np.floor(y0 / res)))
    r1 = min(h - 1, int(np.floor(y1 / res)))
    occ[r0 : r1 + 1, c0 : c1 + 1] = False
    sem[r0 : r1 + 1, c0 : c1 + 1] = sem_value


def _fill_block(
    occ: np.ndarray,
    sem: np.ndarray,
    res: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    sem_value: int,
) -> None:
    """把世界矩形范围写为占用块并赋予语义类别。"""
    h, w = occ.shape
    c0 = max(0, int(np.floor(x0 / res)))
    c1 = min(w - 1, int(np.floor(x1 / res)))
    r0 = max(0, int(np.floor(y0 / res)))
    r1 = min(h - 1, int(np.floor(y1 / res)))
    occ[r0 : r1 + 1, c0 : c1 + 1] = True
    sem[r0 : r1 + 1, c0 : c1 + 1] = sem_value


def build_scene(scene_id: int, split: str, seed: int, cfg: SceneCfg) -> Scene:
    """由随机种子确定性地生成一个房间-走廊场景。"""
    rng = np.random.default_rng(seed)
    res = cfg.res
    width_m = float(rng.integers(cfg.width_range[0], cfg.width_range[1] + 1))
    height_m = float(rng.integers(cfg.height_range[0], cfg.height_range[1] + 1))
    n_rows = int(round(height_m / res))
    n_cols = int(round(width_m / res))
    occ = np.ones((n_rows, n_cols), dtype=bool)
    sem = np.full((n_rows, n_cols), WALL_CLASS, dtype=np.int8)

    # ---- 主走廊 ----
    corr_w = float(rng.uniform(*cfg.corridor_width_range))
    cy = height_m / 2.0
    corr_x0, corr_x1 = 1.4, width_m - 1.4
    corr_y0, corr_y1 = cy - corr_w / 2.0, cy + corr_w / 2.0
    _carve(occ, sem, res, corr_x0, corr_y0, corr_x1, corr_y1)

    # ---- 房间 ----
    corr_len = corr_x1 - corr_x0
    n_rooms = int(np.clip(int(corr_len // 3.6), 4, 6))
    slot_w = corr_len / n_rooms
    classes = list(rng.permutation(len(LANDMARK_SPECS))[:n_rooms])
    rooms: list[Room] = []
    landmarks: list[Landmark] = []
    gap = 0.4
    for k in range(n_rooms):
        xa = corr_x0 + k * slot_w + gap / 2.0
        xb = corr_x0 + (k + 1) * slot_w - gap / 2.0
        side = "top" if (k + int(rng.integers(0, 2))) % 2 == 0 else "bottom"
        depth = float(rng.uniform(*cfg.room_depth_range))
        if side == "top":
            ry0 = corr_y1 + 0.2
            ry1 = ry0 + depth
        else:
            ry1 = corr_y0 - 0.2
            ry0 = ry1 - depth
        _carve(occ, sem, res, xa, ry0, xb, ry1)
        # 门洞：房间 x 范围与走廊重叠区域中心
        ox0 = max(xa + 0.6, corr_x0 + 0.8)
        ox1 = min(xb - 0.6, corr_x1 - 0.8)
        oxc = 0.5 * (ox0 + ox1)
        ow = float(np.clip(rng.uniform(*cfg.opening_width_range), 1.0, (ox1 - ox0)))
        if side == "top":
            _carve(occ, sem, res, oxc - ow / 2, corr_y1, oxc + ow / 2, ry0)
        else:
            _carve(occ, sem, res, oxc - ow / 2, ry1, oxc + ow / 2, corr_y0)
        spec = LANDMARK_SPECS[int(classes[k])]
        cid, name, room_name, _ = spec
        # 地标家具块紧邻门洞内侧放置（保证从走廊透过门洞可见），接近格设在门洞内侧
        offset = float(rng.uniform(0.65, 1.05)) * (1.0 if rng.random() < 0.5 else -1.0)
        bw = float(rng.uniform(0.9, 1.2))
        bx0 = oxc + offset - bw / 2.0
        bx1 = oxc + offset + bw / 2.0
        if bx0 < xa + 0.2:
            bx0, bx1 = xa + 0.2, xa + 0.2 + bw
        if bx1 > xb - 0.2:
            bx1, bx0 = xb - 0.2, xb - 0.2 - bw
        if side == "top":
            block_y0, block_y1 = ry0 + 0.35, ry0 + 0.85
            appr_y = ry0 + 0.20
        else:
            block_y0, block_y1 = ry1 - 0.85, ry1 - 0.35
            appr_y = ry1 - 0.20
        _fill_block(occ, sem, res, bx0, block_y0, bx1, block_y1, cid)
        landmark = Landmark(
            class_id=cid,
            name=name,
            room_name=room_name,
            room_idx=k,
            center=(0.5 * (bx0 + bx1), 0.5 * (block_y0 + block_y1)),
            approach=(oxc, appr_y),
            rect=(bx0, block_y0, bx1, block_y1),
        )
        rooms.append(
            Room(
                idx=k,
                name=room_name,
                rect=(xa, ry0, xb, ry1),
                opening_x=(oxc - ow / 2, oxc + ow / 2),
                side=side,
                landmark=landmark,
            )
        )
        landmarks.append(landmark)

    # ---- 走廊障碍物：靠墙放置、留出 ≥1.5 m 通道，且不遮挡门洞 ----
    n_obs = int(rng.integers(cfg.n_obstacles_range[0], cfg.n_obstacles_range[1] + 1))
    openings = np.array([room.opening_x for room in rooms], dtype=np.float64)
    for _ in range(n_obs):
        for _attempt in range(30):
            ox = float(rng.uniform(corr_x0 + 2.0, corr_x1 - 2.0))
            side_top = bool(rng.integers(0, 2))
            if openings.size:
                dist = np.minimum(np.abs(openings[:, 0] - ox), np.abs(openings[:, 1] - ox))
                if dist.min() < 1.2:
                    continue
            obs_w = float(rng.uniform(0.55, 0.85))
            obs_d = float(rng.uniform(0.45, 0.75))
            if side_top:
                _fill_block(occ, sem, res, ox - obs_w / 2, corr_y1 - obs_d, ox + obs_w / 2, corr_y1, OBSTACLE_CLASS)
            else:
                _fill_block(occ, sem, res, ox - obs_w / 2, corr_y0, ox + obs_w / 2, corr_y0 + obs_d, OBSTACLE_CLASS)
            break

    free = ~occ
    fr, fc = np.nonzero(free)
    free_cells = np.stack([(fc + 0.5) * res, (fr + 0.5) * res], axis=1)
    center_band = np.abs(free_cells[:, 1] - cy) < 0.3
    x_band = (free_cells[:, 0] > corr_x0 + 0.6) & (free_cells[:, 0] < corr_x1 - 0.6)
    spawn_cells = free_cells[center_band & x_band]
    return Scene(
        scene_id=scene_id,
        split=split,
        seed=seed,
        res=res,
        width_m=width_m,
        height_m=height_m,
        occ=occ,
        sem=sem,
        rooms=rooms,
        landmarks=landmarks,
        corridor_rect=(corr_x0, corr_y0, corr_x1, corr_y1),
        corridor_center_y=cy,
        spawn_cells=spawn_cells,
        free_cells=free_cells,
    )


def build_all_scenes(cfg: Config) -> list[Scene]:
    """生成全部 24 个场景：12 train / 6 val_seen / 6 val_unseen。"""
    scene_cfg = cfg.scene
    splits = (
        ["train"] * scene_cfg.n_train
        + ["val_seen"] * scene_cfg.n_val_seen
        + ["val_unseen"] * scene_cfg.n_val_unseen
    )
    scenes: list[Scene] = []
    for i, split in enumerate(splits):
        seed = cfg.seed + 1013 + i * 97
        scenes.append(build_scene(i, split, seed, scene_cfg))
    return scenes


def scene_index(scenes: list[Scene]) -> dict[int, Scene]:
    """按 scene_id 建索引。"""
    return {scene.scene_id: scene for scene in scenes}
