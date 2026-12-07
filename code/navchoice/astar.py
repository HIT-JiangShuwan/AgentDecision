"""峰值图 A* 标注：在同一张 CWP 峰值图上搜索“可执行”轨迹并生成 hop 图文对。

与推理共用同一套 CWP 峰值与 1 m 限幅执行器，保证“训练选项 = 推理选项”。
搜索过程只调用 CWP 与执行器，**不调用 Jev**（selfcheck 用计数器断言这一点）。

算法
----
* 节点 = 位姿 ``(x, y, θ)``（连续存储，量化到 0.25 m / 15° 去重）；
* 边 = 当前位姿的 CWP 峰值，经执行器（整圈转向 + ≤4×0.25 m 前进）得到子节点，
  边代价 = 执行动作数（转向 + 前进）；
* 启发 = 到目标的欧氏距离 / 0.25（每次动作最多前进 0.25 m，故可采纳）；
* 每个节点按 ``f`` 保留 3 个最优子节点；总扩展次数 ≤680；
* 进入目标 1.5 m 带后，在带内按“NE 分箱（0.25 m）最小 → hop 数最少”选取终点；
* 选中路径用执行器从真实起点回放校验，不可执行则整体丢弃。

目标带内选取 NE 分箱使用欧氏距离近似（仿真场景中作为测地距离的一致性代理）。
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np

from .config import Config
from .cwp import Peak, propose_peaks
from .executor import execute_peak
from .geometry import cast_panorama
from .scenes import Scene


@dataclass
class Hop:
    """A* 路径中的一步（选中的峰值 + 执行结果）。"""

    peak: Peak
    n_turn: int
    n_fwd: int
    steps: int
    moved_m: float
    collision: bool
    pose_after: tuple[float, float, float]


@dataclass
class AStarResult:
    """A* 标注结果。"""

    valid: bool
    hops: list[Hop] = field(default_factory=list)
    poses: list[tuple[float, float, float]] = field(default_factory=list)
    cost_steps: int = 0
    expansions: int = 0
    final_ne_m: float = 999.0
    ne_bin: int = 999
    reached_goal_band: bool = False
    message: str = ""

    @property
    def n_hops(self) -> int:
        """路径 hop 数。"""
        return len(self.hops)


@dataclass
class _Node:
    """A* 搜索节点。"""

    pose: tuple[float, float, float]
    g: int
    hops: int
    parent: "_Node | None" = None
    hop: Hop | None = None


class PeakCache:
    """峰值 LRU 缓存：同一量化位姿的 CWP 结果只计算一次（契约要求 ≤2000）。"""

    def __init__(self, scene: Scene, cfg: Config, maxsize: int | None = None) -> None:
        self.scene = scene
        self.cfg = cfg
        self.maxsize = maxsize if maxsize is not None else cfg.astar.cache_size
        self._cache: dict[tuple[int, int, int], list[Peak]] = {}
        self.hits = 0
        self.misses = 0

    def key(self, pose: tuple[float, float, float]) -> tuple[int, int, int]:
        """位姿量化键（0.25 m / 15°）。"""
        q = self.cfg.astar.pos_quant_m
        tq = self.cfg.astar.theta_quant_deg
        x, y, theta = pose
        return (
            int(round(x / q)),
            int(round(y / q)),
            int(round(np.degrees(theta) / tq)) % int(round(360.0 / tq)),
        )

    def get(self, pose: tuple[float, float, float]) -> list[Peak]:
        """返回位姿处的峰值列表（带 LRU 缓存）。"""
        k = self.key(pose)
        if k in self._cache:
            self.hits += 1
            return self._cache[k]
        pano = cast_panorama(
            self.scene.occ,
            self.scene.sem,
            pose[0],
            pose[1],
            pose[2],
            self.scene.res,
            n_rays=120,
            max_range=self.cfg.render.max_range,
            step=self.cfg.render.ray_step,
        )
        peaks, _, _, _ = propose_peaks(self.scene, pose[0], pose[1], pose[2], self.cfg, pano=pano)
        self.misses += 1
        self._cache[k] = peaks
        if len(self._cache) > self.maxsize:
            self._cache.pop(next(iter(self._cache)))
        return peaks


def _euclid(a: tuple[float, float], b: tuple[float, float]) -> float:
    """两点欧氏距离。"""
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def astar_label(
    scene: Scene,
    start_pose: tuple[float, float, float],
    goal_xy: tuple[float, float],
    cfg: Config,
    cache: PeakCache | None = None,
) -> AStarResult:
    """在 CWP 峰值图上做 A* 搜索并返回可执行路径。"""
    ac = cfg.astar
    ec = cfg.executor
    if cache is None:
        cache = PeakCache(scene, cfg)
    cache.key(start_pose)

    def heur(x: float, y: float) -> float:
        return float(np.hypot(goal_xy[0] - x, goal_xy[1] - y)) / ec.fwd_step_m * ac.heur_scale

    start = _Node(pose=(float(start_pose[0]), float(start_pose[1]), float(start_pose[2])), g=0, hops=0)
    nodes: dict[tuple[int, int, int], _Node] = {cache.key(start.pose): start}
    closed: set[tuple[int, int, int]] = set()
    h0 = heur(start.pose[0], start.pose[1])
    heap: list[tuple[float, int, int, _Node]] = [(h0, 0, 0, start)]
    counter = 1
    band: list[_Node] = []
    expansions = 0
    band_extra_limit = 80
    found_at: int | None = None

    while heap and expansions < ac.max_expansions:
        if found_at is not None and expansions >= found_at + band_extra_limit:
            break
        _, g, _, node = heapq.heappop(heap)
        k = cache.key(node.pose)
        if k in closed:
            continue
        closed.add(k)
        expansions += 1
        ne = _euclid((node.pose[0], node.pose[1]), goal_xy)
        if ne <= ac.goal_band_m:
            band.append(node)
            if found_at is None:
                found_at = expansions
            continue
        peaks = cache.get(node.pose)
        children: list[tuple[float, int, tuple[int, int, int], Hop]] = []
        for peak in peaks:
            res = execute_peak(
                scene, node.pose, peak.heading_deg, peak.distance, cfg, cap_1m=True
            )
            if res.steps == 0 or res.failed:
                continue
            nk = cache.key(res.new_pose)
            if nk in closed:
                continue
            g2 = node.g + max(1, int(res.steps))
            hop = Hop(
                peak=peak,
                n_turn=int(res.n_turn),
                n_fwd=int(res.n_fwd),
                steps=int(res.steps),
                moved_m=float(res.moved_m),
                collision=bool(res.collision),
                pose_after=res.new_pose,
            )
            f2 = g2 + heur(res.new_pose[0], res.new_pose[1])
            children.append((f2, g2, nk, hop))
        children.sort(key=lambda t: t[0])
        for f2, g2, nk, hop in children[: ac.max_children_keep]:
            if nk in nodes and nodes[nk].g <= g2:
                continue
            child = _Node(pose=hop.pose_after, g=g2, hops=node.hops + 1, parent=node, hop=hop)
            nodes[nk] = child
            heapq.heappush(heap, (f2, g2, counter, child))
            counter += 1

    if not band:
        return AStarResult(valid=False, expansions=expansions, message="未找到目标带内节点")
    # 目标带内：NE 分箱最小 -> hop 最少 -> 动作数最少
    best = min(
        band,
        key=lambda nd: (
            int(_euclid((nd.pose[0], nd.pose[1]), goal_xy) / ac.pos_quant_m),
            nd.hops,
            nd.g,
        ),
    )
    ne = _euclid((best.pose[0], best.pose[1]), goal_xy)
    chain: list[_Node] = [best]
    while chain[-1].parent is not None:
        chain.append(chain[-1].parent)
    chain.reverse()
    hops = [nd.hop for nd in chain[1:] if nd.hop is not None]
    poses = [node.pose for node in chain]
    # 用执行器从真实起点回放校验
    pose = (float(start_pose[0]), float(start_pose[1]), float(start_pose[2]))
    replay_valid = True
    replay_msg = ""
    for i, hop in enumerate(hops):
        res = execute_peak(scene, pose, hop.peak.heading_deg, hop.peak.distance, cfg, cap_1m=True)
        if res.moved_m < ec.fail_disp_m or res.collision:
            replay_valid = False
            replay_msg = f"第 {i} 步回放不可执行"
            break
        pose = res.new_pose
    return AStarResult(
        valid=replay_valid,
        hops=hops,
        poses=poses,
        cost_steps=int(best.g),
        expansions=expansions,
        final_ne_m=float(ne),
        ne_bin=int(ne / ac.pos_quant_m),
        reached_goal_band=True,
        message=replay_msg,
    )
