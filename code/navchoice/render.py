"""12 视角 RGB-D 前向渲染（numpy 向量化，2.5D 前向视锥模型）。

* 先用 360 条 1° 射线在占用栅格上做深度全景（:func:`geometry.cast_panorama`）；
* 每个视角 FoV=90°（12 视角，30° 间隔，相互重叠），深度图 256×256 由全景列插值得到
  （2.5D 场景无垂直几何，同一方位不同行共享同一深度）；
* RGB 224×224 由命中类别颜色 + 距离雾 + 行向明暗得到；
* 前视图 16 维特征（4 个列分组 × 平均深度/平均 RGB）与整幅 RGB 的统计严格一致，
  闭环评测只计算该特征以避免渲染整幅图像的开销。

渲染只暴露深度与类别颜色，不包含目标坐标等真值信息。
"""

from __future__ import annotations

import numpy as np

from .config import Config, RenderCfg
from .geometry import cast_panorama
from .scenes import CLASS_COLORS, Scene

FOG_COLOR = np.array([205.0, 210.0, 214.0], dtype=np.float32) / 255.0


def _class_color_table() -> np.ndarray:
    """语义类别号 -> 归一化 RGB 颜色表（0~10）。"""
    table = np.zeros((11, 3), dtype=np.float32)
    for cid, color in CLASS_COLORS.items():
        table[cid] = np.asarray(color, dtype=np.float32) / 255.0
    return table


_COLOR_TABLE = _class_color_table()


def panorama(scene: Scene, x: float, y: float, theta: float, cfg: RenderCfg) -> tuple[np.ndarray, np.ndarray]:
    """计算位姿处的深度/类别全景（360 条 1° 射线）。"""
    return cast_panorama(
        scene.occ,
        scene.sem,
        x,
        y,
        theta,
        scene.res,
        n_rays=cfg.n_pano_rays,
        max_range=cfg.max_range,
        step=cfg.ray_step,
    )


def _pano_sample_index(rel_deg: np.ndarray, n_rays: int) -> np.ndarray:
    """相对方位角（度）-> 全景射线索引。"""
    idx = np.rint((rel_deg + 180.0) / (360.0 / n_rays) - 0.5).astype(np.int32)
    return np.clip(idx, 0, n_rays - 1)


def _view_offsets(n_cols: int, fov_deg: float) -> np.ndarray:
    """视角内像素列对应的相对方位角（度），中心为 0。"""
    return -fov_deg / 2.0 + (np.arange(n_cols, dtype=np.float32) + 0.5) * (fov_deg / n_cols)


def _column_colors(depth: np.ndarray, cls: np.ndarray, cfg: RenderCfg) -> np.ndarray:
    """由命中类别与距离计算每列基础颜色（含距离雾）。"""
    base = _COLOR_TABLE[np.clip(cls, 0, 10)]
    fog = cfg.fog_strength * np.clip(depth / cfg.depth_norm, 0.0, 1.0)
    fog = fog[:, None]
    return base * (1.0 - fog) + FOG_COLOR[None, :] * fog


def render_views(
    scene: Scene, x: float, y: float, theta: float, cfg: RenderCfg
) -> tuple[np.ndarray, np.ndarray]:
    """渲染 12 个视角的 RGB 与深度。

    Returns:
        ``rgb``: ``(12, 224, 224, 3)`` uint8；``depth``: ``(12, 256, 256)`` float32（米，
        截断到 ``depth_norm``）。
    """
    pano_d, pano_c = panorama(scene, x, y, theta, cfg)
    n_views = cfg.n_views
    fov = cfg.view_fov_deg
    h_rgb, w_rgb = cfg.view_rgb, cfg.view_rgb
    h_d, w_d = cfg.view_depth, cfg.view_depth
    off_rgb = _view_offsets(w_rgb, fov)
    off_d = _view_offsets(w_d, fov)
    rows = np.arange(h_rgb, dtype=np.float32)[:, None]
    shade = 1.0 + 0.12 * np.cos(np.pi * (2.0 * rows / (h_rgb - 1) - 1.0))  # 行向明暗，均值≈1
    rgb = np.zeros((n_views, h_rgb, w_rgb, 3), dtype=np.uint8)
    depth = np.zeros((n_views, h_d, w_d), dtype=np.float32)
    for v in range(n_views):
        center = v * 360.0 / n_views
        rel = center + off_rgb
        idx = _pano_sample_index(rel, cfg.n_pano_rays)
        d = pano_d[idx]
        c = pano_c[idx]
        colors = _column_colors(d, c, cfg)  # (w, 3)
        img = colors[None, :, :] * shade[:, :, None]
        rgb[v] = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
        rel_d = center + off_d
        idx_d = _pano_sample_index(rel_d, cfg.n_pano_rays)
        d_col = np.clip(pano_d[idx_d], 0.0, cfg.depth_norm)
        depth[v] = np.broadcast_to(d_col[None, :], (h_d, w_d)).copy()
    return rgb, depth


def front_rgb_feature(pano_depth: np.ndarray, pano_cls: np.ndarray, cfg: RenderCfg) -> np.ndarray:
    """由全景计算前视图 16 维 RGB-D 特征（4 个列分组 × 平均深度/平均 RGB）。

    该特征与 :func:`render_views` 中前视 RGB 图像、深度图像的分组平均严格一致
    （行向明暗因子的列均值恰为 1），因此训练与评测共用同一份特征定义。
    """
    n_rays = cfg.n_pano_rays
    # 前视 90°：相对方位 -45° ~ +45°
    rel = np.linspace(-cfg.view_fov_deg / 2.0, cfg.view_fov_deg / 2.0, 96, endpoint=False) + cfg.view_fov_deg / 192.0
    idx = _pano_sample_index(rel, n_rays)
    d = pano_depth[idx]
    c = pano_cls[idx]
    colors = _column_colors(d.astype(np.float32), c, cfg)
    groups = np.array_split(np.arange(rel.size), 4)
    feat = np.zeros(cfg.front_feat_dim, dtype=np.float32)
    for g, cols in enumerate(groups):
        feat[g * 4 + 0] = float(np.clip(np.mean(d[cols]) / cfg.depth_norm, 0.0, 1.0))
        feat[g * 4 + 1 : g * 4 + 4] = np.mean(colors[cols], axis=0)
    return feat


def render_overview(scene: Scene) -> np.ndarray:
    """生成场景俯视语义图（用于调试 / 附图底图），返回 ``(H,W,3)`` uint8。"""
    img = _COLOR_TABLE[np.clip(scene.sem, 0, 10)].copy()
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
