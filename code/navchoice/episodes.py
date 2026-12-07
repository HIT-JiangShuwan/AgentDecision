"""情节（episode）生成：起点/目标采样、2–4 条款指令生成与参考路径。

一条情节由以下要素组成：

* 起点位姿：走廊中轴线附近的自由格，机头朝向前方 ≥3 m 自由空间；
* 目标：末条款地标的“可通行接近格”，与起点测地距离 8–26 m；
* 条款链：由参考测地路径经过的地标按顺序抽取 1–2 个中间地标 + 末地标（目标）；
* 指令：每个条款一句，含房间名、地标名与方位词（左转/右转/直行/停下），
  条款间用“。”分隔，总长 ≤280 字符（契约要求）。

条款链中每个条款对应的隐藏“接近格”用于生成 A* 标注中的条款完成标签，决策模型
只能看到指令文本与观测，不直接读取隐藏坐标。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import Config
from .geometry import (
    bfs_geodesic,
    geodesic_path,
    path_length,
    resample_path_world,
    world_to_cell,
    wrap_deg,
)
from .scenes import Landmark, Scene


@dataclass
class Episode:
    """一条导航情节。"""

    episode_id: str
    scene_id: int
    split: str
    start: tuple[float, float, float]  # (x, y, theta/rad)
    goal_xy: tuple[float, float]
    goal_landmark_class: int
    clauses: list[str]
    clause_points: list[tuple[float, float]]  # 隐藏：每条款地标接近格
    clause_classes: list[int]
    instruction: str
    ref_path: np.ndarray  # (M,2) 参考测地路径（世界坐标）
    route_length_m: float
    # A* 标注后填充
    n_hops: int = 0
    astar_cost_steps: int = 0
    astar_path: list[list[float]] = field(default_factory=list)
    n_hop_pairs: int = 0

    def to_dict(self) -> dict[str, Any]:
        """序列化为 JSON 字典（路径保留 2 位小数以控制体积）。"""
        return {
            "episode_id": self.episode_id,
            "scene_id": int(self.scene_id),
            "split": self.split,
            "start": [round(float(self.start[0]), 3), round(float(self.start[1]), 3),
                      round(float(np.degrees(self.start[2])), 2)],
            "goal_xy": [round(float(self.goal_xy[0]), 3), round(float(self.goal_xy[1]), 3)],
            "goal_landmark_class": int(self.goal_landmark_class),
            "clauses": list(self.clauses),
            "clause_points": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in self.clause_points],
            "clause_classes": [int(c) for c in self.clause_classes],
            "instruction": self.instruction,
            "route_length_m": round(float(self.route_length_m), 3),
            "ref_path": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in self.ref_path],
            "n_hops": int(self.n_hops),
            "astar_cost_steps": int(self.astar_cost_steps),
            "astar_path": [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)]
                           for p in self.astar_path],
            "n_hop_pairs": int(self.n_hop_pairs),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Episode":
        """从 JSON 字典恢复（用于评测脚本）。"""
        start = (float(d["start"][0]), float(d["start"][1]), float(np.radians(d["start"][2])))
        path = np.asarray(d.get("ref_path", []), dtype=np.float64).reshape(-1, 2)
        return Episode(
            episode_id=str(d["episode_id"]),
            scene_id=int(d["scene_id"]),
            split=str(d["split"]),
            start=start,
            goal_xy=(float(d["goal_xy"][0]), float(d["goal_xy"][1])),
            goal_landmark_class=int(d["goal_landmark_class"]),
            clauses=[str(c) for c in d["clauses"]],
            clause_points=[(float(p[0]), float(p[1])) for p in d.get("clause_points", [])],
            clause_classes=[int(c) for c in d.get("clause_classes", [])],
            instruction=str(d["instruction"]),
            ref_path=path,
            route_length_m=float(d.get("route_length_m", 0.0)),
            n_hops=int(d.get("n_hops", 0)),
            astar_cost_steps=int(d.get("astar_cost_steps", 0)),
            astar_path=[[float(v) for v in row] for row in d.get("astar_path", [])],
            n_hop_pairs=int(d.get("n_hop_pairs", 0)),
        )


def _forward_clear(
    scene: Scene, x: float, y: float, theta: float, dist: float, step: float = 0.1
) -> bool:
    """检查机头方向前方 ``dist`` 米是否全为自由格。"""
    n = int(dist / step)
    t = np.arange(1, n + 1, dtype=np.float64) * step
    xs = x + np.cos(theta) * t
    ys = y + np.sin(theta) * t
    hy, wx = scene.occ.shape
    cols = np.clip((xs / scene.res).astype(np.int32), 0, wx - 1)
    rows = np.clip((ys / scene.res).astype(np.int32), 0, hy - 1)
    return bool(np.all(~scene.occ[rows, cols]))


def _turn_word(path: np.ndarray, j: int, window: int = 12) -> str:
    """由参考路径在 j 处的前后方向变化得到方位词（左转/右转/直行）。"""
    n = path.shape[0]
    a = path[max(0, j - window)]
    b = path[j]
    c = path[min(n - 1, j + window)]
    v1 = b - a
    v2 = c - b
    cross = float(v1[0] * v2[1] - v1[1] * v2[0])
    dot = float(v1[0] * v2[0] + v1[1] * v2[1])
    ang = float(np.degrees(np.arctan2(cross, dot)))
    if ang > 35.0:
        return "左转"
    if ang < -35.0:
        return "右转"
    return "直行"


def _clause_sentence(
    lm: Landmark, direction: str, final: bool, rng: np.random.Generator
) -> str:
    """生成一个条款的自然语言句子（专利说明书风格）。"""
    room, name = lm.room_name, lm.name
    if final:
        template = rng.integers(0, 2)
        if template == 0:
            return f"进入{room}，在{name}旁停下"
        return f"走到{room}的{name}旁停下"
    template = int(rng.integers(0, 3))
    if template == 0:
        return f"走过{room}，在{name}旁{direction}"
    if template == 1:
        return f"经过{room}，在{name}旁{direction}"
    return f"进入{room}，在{name}旁{direction}"


def _derive_clauses(
    scene: Scene,
    path: np.ndarray,
    goal_lm: Landmark,
    rng: np.random.Generator,
    cfg: Config,
) -> tuple[list[Landmark], list[int], list[str]] | None:
    """从参考路径派生 2–4 个条款（地标链 + 方位词 + 句子）。"""
    n = path.shape[0]
    if n < 30:
        return None
    radius = cfg.episode.clause_visit_radius + 0.3
    hits: list[tuple[int, Landmark]] = []
    for lm in scene.landmarks:
        if lm.class_id == goal_lm.class_id:
            continue
        d = np.linalg.norm(path - np.asarray(lm.approach)[None, :], axis=1)
        j = int(np.argmin(d))
        if d[j] <= radius and int(0.10 * n) <= j <= int(0.90 * n):
            hits.append((j, lm))
    if not hits:
        return None
    hits.sort(key=lambda t: t[0])
    max_inter = max(1, min(cfg.episode.max_clauses - 1, 2))
    n_inter = 1 if len(hits) == 1 else int(rng.integers(1, max_inter + 1))
    if n_inter == 1:
        chosen = [hits[int(rng.integers(0, len(hits)))]]
    else:
        q1 = max(0, len(hits) // 4)
        q3 = min(len(hits) - 1, (3 * len(hits)) // 4)
        idxs = sorted({q1, q3})
        chosen = [hits[i] for i in idxs]
        if len(chosen) < 2:  # 极端情况下补一个
            chosen.append(hits[-1])
    chosen.sort(key=lambda t: t[0])
    landmarks = [lm for _, lm in chosen] + [goal_lm]
    direction_words: list[str] = []
    for j, lm in chosen:
        direction_words.append(_turn_word(path, j))
    direction_words.append("停下")
    sentences: list[str] = []
    for i, (lm, direction) in enumerate(zip(landmarks, direction_words)):
        final = i == len(landmarks) - 1
        sentences.append(_clause_sentence(lm, direction, final, rng))
    return landmarks, [lm.class_id for lm in landmarks], sentences


_BFS_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def _goal_field(scene: Scene, goal_xy: tuple[float, float], res: float) -> np.ndarray:
    """按 (场景号, 目标格) 缓存的测地距离场（情节采样用）。"""
    r, c = world_to_cell(goal_xy[0], goal_xy[1], res)
    key = (scene.scene_id, r, c)
    field = _BFS_CACHE.get(key)
    if field is None:
        field = bfs_geodesic(scene.occ, (r, c), res)
        if len(_BFS_CACHE) >= 128:
            _BFS_CACHE.pop(next(iter(_BFS_CACHE)))
        _BFS_CACHE[key] = field
    return field


def sample_episode(
    scene: Scene, ep_idx: int, rng: np.random.Generator, cfg: Config, split: str
) -> Episode | None:
    """采样一条情节；80 次尝试仍失败则返回 ``None``。"""
    ep_cfg = cfg.episode
    res = scene.res
    cells = scene.spawn_cells
    if cells.shape[0] == 0:
        return None
    for _attempt in range(80):
        east = bool(rng.integers(0, 2))
        if east:
            cand = cells[(cells[:, 0] > 3.0) & (cells[:, 0] < scene.width_m - 9.0)]
        else:
            cand = cells[(cells[:, 0] > 9.0) & (cells[:, 0] < scene.width_m - 3.0)]
        if cand.shape[0] == 0:
            continue
        x, y = cand[int(rng.integers(0, cand.shape[0]))]
        theta = (0.0 if east else np.pi) + float(rng.uniform(-0.10, 0.10))
        if not _forward_clear(scene, float(x), float(y), float(theta), ep_cfg.start_forward_clear):
            continue
        goal_cands = [
            lm for lm in scene.landmarks
            if ((lm.approach[0] - x) > 5.0 if east else (x - lm.approach[0]) > 5.0)
        ]
        if not goal_cands:
            continue
        goal_lm = goal_cands[int(rng.integers(0, len(goal_cands)))]
        goal_xy = (float(goal_lm.approach[0]), float(goal_lm.approach[1]))
        field = _goal_field(scene, goal_xy, res)
        sr, sc_ = world_to_cell(float(x), float(y), res)
        if field[sr, sc_] < 0:
            continue
        d_start = float(field[sr, sc_])
        if not (ep_cfg.min_route_m <= d_start <= ep_cfg.max_route_m):
            continue
        path_rc = geodesic_path(field, (sr, sc_))
        path = resample_path_world(path_rc, res)
        route_len = path_length(path)
        clauses = _derive_clauses(scene, path, goal_lm, rng, cfg)
        if clauses is None:
            continue
        landmarks, classes, sentences = clauses
        instruction = "。".join(sentences) + "。"
        if len(instruction) > ep_cfg.instruction_chars:
            continue
        clause_points = [tuple(lm.approach) for lm in landmarks]
        return Episode(
            episode_id=f"{split}_s{scene.scene_id:02d}_e{ep_idx:03d}",
            scene_id=scene.scene_id,
            split=split,
            start=(float(x), float(y), float(theta)),
            goal_xy=goal_xy,
            goal_landmark_class=int(goal_lm.class_id),
            clauses=sentences,
            clause_points=[(float(p[0]), float(p[1])) for p in clause_points],
            clause_classes=classes,
            instruction=instruction,
            ref_path=path,
            route_length_m=route_len,
        )
    return None


def sample_episodes(
    scenes: list[Scene],
    split: str,
    count: int,
    cfg: Config,
    seed_offset: int = 0,
) -> list[Episode]:
    """在指定划分的场景上采样 ``count`` 条情节（尽量均摊到各场景）。"""
    pool = [s for s in scenes if s.split == split]
    if not pool:
        raise ValueError(f"没有 split={split} 的场景")
    episodes: list[Episode] = []
    rng = np.random.default_rng(cfg.seed + 17_003 + seed_offset)
    ep_idx = 0
    attempts = 0
    while len(episodes) < count and attempts < count * 60:
        scene = pool[len(episodes) % len(pool)]
        ep = sample_episode(scene, ep_idx, rng, cfg, split)
        attempts += 1
        ep_idx += 1
        if ep is not None:
            episodes.append(ep)
    return episodes
