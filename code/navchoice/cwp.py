"""冻结候选路点预测器（CWP）：120×12 极坐标热图 + NMS 保留 ≤5 峰值。

热图定义
--------
``H[h][k] = vis(h) · gate(dist_k, vis(h)) · clearance(h,k) · conf(h)``

* ``h``：机体逆时针相对方位 bin（120 个，3°/bin，bin 中心 = -180°+(h+0.5)×3°）；
* ``k``：距离 bin（12 个，中心距离 (k+1)×0.25 m，即 0.25~3.0 m）；
* ``vis(h)``：该方位自由距离（360 条 1° 射线全景，裁剪到最大量程）；
* ``gate``：以 ``min(vis, 3.0 m)`` 为中心的高斯核，候选超过自由距离时置零；
* ``clearance``：候选点及其前向 0.1 m、左右 ±0.35 m 采样的平均自由度；
* ``conf``：视角质量（该方位偏离所属 30° 视角中心越多，衰减越大）。

proposer 噪声（契约要求）：10% 概率丢弃“偏离视角中心最远”的候选峰值、正前方 8% 偏好
偏置、σ=0.03 的数值噪声。CWP 只读几何与深度、不读指令。NMS 为 3×3 局部极大 +
抑制半径 6° × 0.5 m，按分数保留 ≤5 个峰值，峰值字段与论文一致。

随机性说明：proposer 噪声的随机数发生器由 ``(场景号, 位姿, 噪声盐)`` 派生的固定种子
构造，因此同一位姿重复调用得到相同峰值（A* 的 LRU 缓存与评测均依赖该确定性）。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .config import Config, CwpCfg
from .geometry import body_to_world, wrap_deg
from .render import panorama
from .scenes import Scene


@dataclass(frozen=True)
class Peak:
    """一个候选路点峰值（论文七元组 + 内部分箱信息）。"""

    idx: int
    distance: float
    heading_deg: float
    fwd: float
    left: float
    score: float
    view_idx: int
    az_bin: int
    dist_bin: int
    world_xy: tuple[float, float]

    def to_dict(self) -> dict[str, float | int]:
        """序列化（七元组 + 世界坐标，供附图/数据文件使用）。"""
        return {
            "idx": int(self.idx),
            "distance": round(float(self.distance), 4),
            "heading_deg": round(float(self.heading_deg), 3),
            "fwd": round(float(self.fwd), 4),
            "left": round(float(self.left), 4),
            "score": round(float(self.score), 5),
            "view_idx": int(self.view_idx),
            "az_bin": int(self.az_bin),
            "dist_bin": int(self.dist_bin),
            "world_x": round(float(self.world_xy[0]), 4),
            "world_y": round(float(self.world_xy[1]), 4),
        }


def _pose_rng(scene: Scene, x: float, y: float, theta: float, salt: int = 0) -> np.random.Generator:
    """由位姿派生的确定性随机数发生器（保证同一观测可复现）。"""
    key = (
        scene.scene_id * 1_000_003
        + int(round(x * 100)) * 7_919
        + int(round(y * 100)) * 104_729
        + int(round(np.degrees(theta))) * 1_299_709
        + salt * 15_485_863
    ) % (2**31)
    return np.random.default_rng(key)


def _pano_vis(pano_depth: np.ndarray, cfg: CwpCfg) -> np.ndarray:
    """把全景深度映射到 120 个 3° 方位 bin 的自由距离。

    若全景为 120 条射线（A* 标注的快路径）则直接一一对应；若为 360 条 1° 射线
    （完整渲染）则取每个 bin 中心最近的射线。
    """
    n = pano_depth.shape[0]
    h = np.arange(cfg.n_az_bins)
    idx = np.rint((h + 0.5) * n / cfg.n_az_bins - 0.5).astype(np.int32)
    return pano_depth[np.clip(idx, 0, n - 1)].astype(np.float32)


def heatmap(
    scene: Scene,
    x: float,
    y: float,
    theta: float,
    cfg: Config,
    pano: tuple[np.ndarray, np.ndarray] | None = None,
    noise_salt: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算一张 120×12 热图（含 proposer 数值噪声）。

    Returns:
        ``(H, pano_depth, pano_cls)``；``H`` 形状 ``(120, 12)``。
    """
    cc = cfg.cwp
    rc = cfg.render
    if pano is None:
        pano = panorama(scene, x, y, theta, rc)
    pano_d, pano_c = pano
    vis = np.clip(_pano_vis(pano_d, cc), 0.05, rc.max_range)

    delta = -180.0 + (np.arange(cc.n_az_bins, dtype=np.float32) + 0.5) * cc.az_bin_deg  # (120,)
    rel = np.radians(delta)
    cos_d = np.cos(rel).astype(np.float32)
    sin_d = np.sin(rel).astype(np.float32)
    dists = np.array([(k + 1) * cc.dist_step for k in range(cc.n_dist_bins)], dtype=np.float32)

    # ---- vis · gate ----
    target = np.minimum(vis, cc.max_dist)[:, None]
    gate = np.exp(-0.5 * ((dists[None, :] - target) / cc.gate_sigma) ** 2)
    gate = np.where(dists[None, :] > vis[:, None] + 0.05, 0.0, gate)
    vis_term = np.clip(vis / rc.max_range, 0.10, 1.0)[:, None]

    # ---- clearance（候选点、前向 0.1 m、左右 ±0.35 m 四点采样）----
    fx, fy = float(np.cos(theta)), float(np.sin(theta))
    lx, ly = float(-np.sin(theta)), float(np.cos(theta))
    clearance = np.zeros((cc.n_az_bins, cc.n_dist_bins), dtype=np.float32)
    hy, wx = scene.occ.shape
    samples = ((0.0, 0.0), (cc.clearance_fwd, 0.0), (0.0, cc.clearance_lat), (0.0, -cc.clearance_lat))
    free_list = []
    for df, dl in samples:
        dd = dists[None, :] + df
        sx = x + dd * (fx * cos_d[:, None] + lx * sin_d[:, None]) + dl * lx
        sy = y + dd * (fy * cos_d[:, None] + ly * sin_d[:, None]) + dl * ly
        cols = np.clip((sx / scene.res).astype(np.int32), 0, wx - 1)
        rows = np.clip((sy / scene.res).astype(np.int32), 0, hy - 1)
        free_list.append(~scene.occ[rows, cols])
    free_arr = np.stack(free_list, axis=-1)  # (120,12,4)
    clearance = free_arr.mean(axis=-1).astype(np.float32)
    clearance = np.where(free_arr[..., 0], np.maximum(clearance, 0.25), 0.0)

    # ---- conf · 正前方偏好 ----
    view_idx = np.rint(delta / (360.0 / rc.n_views)).astype(np.int32) % rc.n_views
    offset = delta - view_idx * (360.0 / rc.n_views)
    conf = (1.0 - cc.conf_decay * (offset / (180.0 / rc.n_views)) ** 2).astype(np.float32)
    fwd_bias = np.where(np.abs(delta) <= cc.fwd_bias_deg, 1.0 + cc.fwd_bias, 1.0).astype(np.float32)

    H = vis_term * gate * clearance * conf[:, None] * fwd_bias[:, None]
    rng = _pose_rng(scene, x, y, theta, salt=noise_salt)
    H = H * (1.0 + rng.normal(0.0, cc.noise_sigma, size=H.shape))
    return np.clip(H, 0.0, 1.0).astype(np.float32), pano_d, pano_c


def _local_maxima(H: np.ndarray) -> np.ndarray:
    """120×12 热图上的 3×3 局部极大（方位轴循环，距离轴不循环）。"""
    h, k = H.shape
    mask = np.ones_like(H, dtype=bool)
    for dh in (-1, 0, 1):
        base = np.roll(H, dh, axis=0)
        for dk in (-1, 0, 1):
            if dh == 0 and dk == 0:
                continue
            if dk < 0:
                shifted = np.concatenate([np.full((h, 1), -1.0, dtype=H.dtype), base[:, : k - 1]], axis=1)
            elif dk > 0:
                shifted = np.concatenate([base[:, 1:], np.full((h, 1), -1.0, dtype=H.dtype)], axis=1)
            else:
                shifted = base
            mask &= H >= shifted
    return mask


def _circ_bin_dist(a: int, b: int, n: int) -> int:
    """环形 bin 距离。"""
    d = abs(int(a) - int(b))
    return min(d, n - d)


def _peak_common(
    az_bin: int, dist_bin: int, score: float, x: float, y: float, theta: float, cfg: Config
) -> Peak:
    """由分箱下标构造峰值对象（未编号）。"""
    cc = cfg.cwp
    distance = float((dist_bin + 1) * cc.dist_step)
    heading = float(-180.0 + (az_bin + 0.5) * cc.az_bin_deg)
    fwd = distance * float(np.cos(np.radians(heading)))
    left = distance * float(np.sin(np.radians(heading)))
    wx, wy = body_to_world(x, y, theta, fwd, left)
    view_idx = int(np.rint(heading / (360.0 / cfg.render.n_views))) % cfg.render.n_views
    return Peak(
        idx=0,
        distance=distance,
        heading_deg=heading,
        fwd=fwd,
        left=left,
        score=float(score),
        view_idx=view_idx,
        az_bin=int(az_bin),
        dist_bin=int(dist_bin),
        world_xy=(wx, wy),
    )


def nms_peaks(
    H: np.ndarray, x: float, y: float, theta: float, cfg: Config, scene: Scene | None = None,
    noise_salt: int = 0,
) -> list[Peak]:
    """在热图上做 NMS，返回按分数降序、≤5 个峰值（含 10% 丢弃最差候选的噪声）。"""
    cc = cfg.cwp
    cand = _local_maxima(H) & (H >= cc.score_thresh)
    hs, ks = np.nonzero(cand)
    order = np.argsort(H[hs, ks])[::-1]
    az_rad = max(1, int(round(cc.nms_az_rad_deg / cc.az_bin_deg)))
    dist_rad = max(1, int(round(cc.nms_dist_rad_m / cc.dist_step)))
    kept: list[tuple[int, int, float]] = []
    for oi in order:
        h_i, k_i = int(hs[oi]), int(ks[oi])
        suppressed = False
        for h_j, k_j, _ in kept:
            if _circ_bin_dist(h_i, h_j, cc.n_az_bins) <= az_rad and abs(k_i - k_j) <= dist_rad:
                suppressed = True
                break
        if not suppressed:
            kept.append((h_i, k_i, float(H[h_i, k_i])))
        if len(kept) >= cc.max_peaks:
            break
    peaks = [_peak_common(h_i, k_i, score, x, y, theta, cfg) for h_i, k_i, score in kept]
    peaks.sort(key=lambda p: -p.score)
    # proposer 噪声：10% 概率丢弃方位质量最差（最偏离视角中心）的候选
    if len(peaks) > 1:
        offsets = [abs(wrap_deg(p.heading_deg - p.view_idx * (360.0 / cfg.render.n_views))) for p in peaks]
        worst = int(np.argmax(offsets))
        if scene is not None:
            rng = _pose_rng(scene, x, y, theta, salt=noise_salt + 1)
        else:
            rng = np.random.default_rng(
                (int(round(x * 100)) * 31 + int(round(y * 100)) * 7
                 + int(round(np.degrees(theta))) + noise_salt * 97) % (2**31)
            )
        if rng.random() < cc.drop_worst_prob:
            peaks.pop(worst)
    return [replace(p, idx=i) for i, p in enumerate(peaks)]


def propose_peaks(
    scene: Scene,
    x: float,
    y: float,
    theta: float,
    cfg: Config,
    pano: tuple[np.ndarray, np.ndarray] | None = None,
    cfg_override: CwpCfg | None = None,
    noise_salt: int = 0,
) -> tuple[list[Peak], np.ndarray, np.ndarray, np.ndarray]:
    """完整 CWP 前向：渲染全景 -> 热图 -> NMS 峰值。

    Returns:
        ``(peaks, H, pano_depth, pano_cls)``。
    """
    cfg_full = cfg if cfg_override is None else replace(cfg, cwp=cfg_override)
    H, pano_d, pano_c = heatmap(scene, x, y, theta, cfg_full, pano=pano, noise_salt=noise_salt)
    peaks = nms_peaks(H, x, y, theta, cfg_full, scene=scene, noise_salt=noise_salt)
    return peaks, H, pano_d, pano_c


def landmark_sight(
    pano_depth: np.ndarray,
    pano_cls: np.ndarray,
    n_landmarks: int = 8,
    base_class: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从 360° 全景中统计每类地标的可见性。

    Returns:
        ``(visible, min_dist, min_rel_deg)``，均为 ``(8,)`` 数组；未可见时距离记 99。
    """
    n = n_landmarks
    visible = np.zeros(n, dtype=np.float32)
    min_dist = np.full(n, 99.0, dtype=np.float32)
    min_rel = np.zeros(n, dtype=np.float32)
    rel = -180.0 + (np.arange(pano_depth.shape[0], dtype=np.float32) + 0.5) * (
        360.0 / pano_depth.shape[0]
    )
    for c in range(n):
        m = pano_cls == (base_class + c)
        if m.any():
            d = pano_depth[m]
            j = int(np.argmin(d))
            visible[c] = 1.0
            min_dist[c] = float(d[j])
            min_rel[c] = float(rel[m][j])
    return visible, min_dist, min_rel


def direction_sight(
    pano_depth: np.ndarray,
    pano_cls: np.ndarray,
    heading_deg: float,
    window_deg: float,
    n_landmarks: int = 8,
    base_class: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """统计某一候选方位 ±window 窗口内的地标可见性（选项 grounding 特征）。

    Returns:
        ``(visible, min_dist)``，均为 ``(8,)``；某类地标在窗口内被命中则 visible=1。
    """
    n_rays = pano_depth.shape[0]
    step = 360.0 / n_rays
    center = (heading_deg + 360.0) % 360.0
    rel = np.arange(n_rays, dtype=np.float32) * step + step / 2.0
    diff = np.abs((rel - center + 180.0) % 360.0 - 180.0)
    win = diff <= window_deg
    cls_win = pano_cls[win]
    dist_win = pano_depth[win]
    visible = np.zeros(n_landmarks, dtype=np.float32)
    min_dist = np.full(n_landmarks, 99.0, dtype=np.float32)
    for c in range(n_landmarks):
        m = cls_win == (base_class + c)
        if m.any():
            visible[c] = 1.0
            min_dist[c] = float(dist_win[m].min())
    return visible, min_dist


def reference_points_from_path(
    poses: np.ndarray,
    path: np.ndarray,
    min_ahead: float = 2.2,
    max_ahead: float = 4.0,
    max_angle_deg: float = 45.0,
) -> tuple[np.ndarray, np.ndarray]:
    """为一组位姿在真值路径上寻找“前方 ≥2.2 m 的首个真值位置”。

    Returns:
        ``(ref_xy (N,2), valid (N,))``；无合法参考点的位姿 valid=0。
    """
    ref = np.zeros((poses.shape[0], 2), dtype=np.float64)
    valid = np.zeros(poses.shape[0], dtype=bool)
    for i, (x, y, theta) in enumerate(poses):
        d = np.linalg.norm(path - np.array([x, y])[None, :], axis=1)
        ahead = path[d >= min_ahead]
        dists = d[d >= min_ahead]
        if ahead.shape[0] == 0:
            continue
        for j in np.argsort(dists):
            if dists[j] > max_ahead:
                break
            delta = wrap_deg(
                np.degrees(np.arctan2(ahead[j, 1] - y, ahead[j, 0] - x)) - np.degrees(theta)
            )
            if abs(float(delta)) <= max_angle_deg:
                ref[i] = ahead[j]
                valid[i] = True
                break
    return ref, valid


def coverage_diagnostic(
    scene: Scene,
    poses: np.ndarray,
    ref_points: np.ndarray,
    cfg: Config,
    variant: str = "official",
) -> dict[str, float | int | str]:
    """CWP 覆盖诊断：峰值是否落在参考点同一 dist-heading bin 或机体系 0.5 m 内。

    探针变体通过放大 proposer 噪声与丢弃概率模拟“噪声+ / 噪声++”。
    """
    cc = cfg.cwp
    if variant == "official":
        cc_use = cc
    elif variant == "probe_noise_plus":
        cc_use = replace(
            cc,
            noise_sigma=cc.noise_sigma * 2.0,
            drop_worst_prob=min(0.5, cc.drop_worst_prob * 2.5),
        )
    elif variant == "probe_noise_plusplus":
        cc_use = replace(
            cc,
            noise_sigma=cc.noise_sigma * 3.0,
            drop_worst_prob=min(0.6, cc.drop_worst_prob * 4.0),
            score_thresh=cc.score_thresh * 1.15,
        )
    else:
        raise ValueError(f"未知覆盖诊断变体: {variant}")
    n_cov = 0
    for i in range(poses.shape[0]):
        x, y, theta = float(poses[i, 0]), float(poses[i, 1]), float(poses[i, 2])
        peaks, _, _, _ = propose_peaks(scene, x, y, theta, cfg, cfg_override=cc_use)
        rx, ry = float(ref_points[i, 0]), float(ref_points[i, 1])
        d_ref = float(np.hypot(rx - x, ry - y))
        heading_ref = float(wrap_deg(np.degrees(np.arctan2(ry - y, rx - x)) - np.degrees(theta)))
        k_ref = int(np.clip(round(d_ref / cc.dist_step) - 1, 0, cc.n_dist_bins - 1))
        h_ref = int(np.clip(np.floor((heading_ref + 180.0) / cc.az_bin_deg), 0, cc.n_az_bins - 1))
        covered = False
        for p in peaks:
            if p.az_bin == h_ref and p.dist_bin == k_ref:
                covered = True
                break
            bx, by = p.world_xy
            if np.hypot(bx - rx, by - ry) <= 0.5:
                covered = True
                break
        n_cov += int(covered)
    n = int(poses.shape[0])
    return {
        "method": {
            "official": "官方式(CWP)",
            "probe_noise_plus": "探针1(噪声+)",
            "probe_noise_plusplus": "探针2(噪声++)",
        }[variant],
        "variant": variant,
        "n_poses": n,
        "n_covered": n_cov,
        "coverage_rate": round(n_cov / max(n, 1), 4),
    }
