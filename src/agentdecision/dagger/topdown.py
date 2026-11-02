"""把 gt 折线和候选画到 Habitat 可走区域俯视图上，供人工筛查。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..candidates import body_to_world

_YELLOW = (255, 210, 0)
_GRAY = (90, 90, 90)
_RED = (220, 40, 40)
_BLUE = (40, 90, 220)
_ORANGE = (255, 140, 0)
_GREEN = (30, 180, 70)
_CYAN = (0, 190, 210)
LABEL_PX = 32
_FONT_PATHS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
)


def label_font() -> ImageFont.FreeTypeFont:
    for path in _FONT_PATHS:
        if Path(path).is_file():
            return ImageFont.truetype(path, LABEL_PX)
    raise FileNotFoundError("找不到 DejaVu Sans Bold，无法标大号路点编号")


class FloorMaps:
    """同一场景、同一层的俯视网格只渲染一次。"""

    def __init__(self, sim: Any) -> None:
        self.sim = sim
        self._cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    def get(self, height: float) -> tuple[np.ndarray, np.ndarray]:
        key = round(float(height) * 2) / 2
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        from habitat.utils.visualizations import maps

        grid = maps.get_topdown_map(self.sim.pathfinder, key, map_resolution=1024, draw_border=True)
        color = np.asarray(maps.colorize_topdown_map(grid))
        cached = (walkable_mask(grid), color)
        self._cache[key] = cached
        return cached


def render_floor(
    *,
    walkable: np.ndarray,
    color: np.ndarray,
    sim: Any,
    locations: Sequence[Sequence[float]],
    origin: Sequence[float],
    forward: Sequence[float],
    markers: Sequence[tuple[float, float, int]],
    chosen: int | None,
    stop: bool,
    font: ImageFont.ImageFont | None = None,
) -> Image.Image:
    pen = font or label_font()
    shape = walkable.shape[:2]
    base = Image.fromarray(np.asarray(color))
    draw = ImageDraw.Draw(base)
    path_px = [_project(sim, shape, point) for point in locations]
    for left, right in zip(path_px, path_px[1:]):
        blocked = segment_blocked(walkable, left[0], right[0])
        draw.line([left[1], right[1]], fill=_RED if blocked else _BLUE, width=3)
    agent_cell, agent_px = _project(sim, shape, origin)
    _ahead_cell, ahead_px = _project(sim, shape, body_to_world(tuple(origin), tuple(forward), 0.6, 0.0))
    crop_points = [item[1] for item in path_px]
    crop_points.append(agent_px)
    for forward_m, left_m, index in markers:
        world = body_to_world(tuple(origin), tuple(forward), forward_m, left_m)
        cell, pixel = _project(sim, shape, world)
        crop_points.append(pixel)
        in_wall = not _inside(walkable, cell)
        is_chosen = (not stop) and index == chosen
        if is_chosen and (in_wall or segment_blocked(walkable, agent_cell, cell)):
            ink = _RED
        elif is_chosen:
            ink = _YELLOW
        elif in_wall:
            ink = _RED
        else:
            ink = _GRAY
        if is_chosen:
            draw.line([agent_px, pixel], fill=ink, width=2)
        _dot(draw, pixel, index, ink, radius=8 if is_chosen else 5, font=pen)
    _agent_mark(draw, agent_px, ahead_px)
    if stop:
        draw.text(
            (agent_px[0] + 14, agent_px[1] - LABEL_PX),
            "STOP",
            font=pen,
            fill=_YELLOW,
            stroke_width=3,
            stroke_fill=(0, 0, 0),
        )
    return _crop(base, crop_points)


def walkable_mask(grid: np.ndarray) -> np.ndarray:
    """可走格向外扩一格，避免门框上的像素被算成穿墙。"""

    valid = grid == 1
    mask = valid.copy()
    mask[1:] |= valid[:-1]
    mask[:-1] |= valid[1:]
    mask[:, 1:] |= valid[:, :-1]
    mask[:, :-1] |= valid[:, 1:]
    return mask


def segment_blocked(walkable: np.ndarray, start: tuple[int, int], end: tuple[int, int]) -> bool:
    gx0, gy0 = start
    gx1, gy1 = end
    steps = max(abs(gx1 - gx0), abs(gy1 - gy0), 1)
    height, width = walkable.shape[:2]
    for step in range(steps + 1):
        gx = int(round(gx0 + (gx1 - gx0) * step / steps))
        gy = int(round(gy0 + (gy1 - gy0) * step / steps))
        if gx < 0 or gy < 0 or gx >= height or gy >= width or not bool(walkable[gx, gy]):
            return True
    return False


def _project(sim: Any, shape: tuple[int, int], point: Sequence[float]) -> tuple[tuple[int, int], tuple[int, int]]:
    from habitat.utils.visualizations import maps

    row, col = maps.to_grid(float(point[2]), float(point[0]), shape, sim=sim)
    return (int(row), int(col)), (int(col), int(row))


def _inside(walkable: np.ndarray, cell: tuple[int, int]) -> bool:
    row, col = cell
    return 0 <= row < walkable.shape[0] and 0 <= col < walkable.shape[1] and bool(walkable[row, col])


def _dot(
    draw: ImageDraw.ImageDraw,
    pixel: tuple[int, int],
    index: int,
    color: tuple[int, int, int],
    *,
    radius: int,
    font: ImageFont.ImageFont,
) -> None:
    x, y = pixel
    draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=color)
    draw.text(
        (x + radius + 4, y - LABEL_PX // 2),
        str(index),
        font=font,
        fill=color,
        stroke_width=3,
        stroke_fill=(0, 0, 0),
    )


def _agent_mark(draw: ImageDraw.ImageDraw, origin: tuple[int, int], ahead: tuple[int, int]) -> None:
    ox, oy = origin
    dx, dy = ahead[0] - ox, ahead[1] - oy
    norm = math.hypot(dx, dy) or 1.0
    dx, dy = dx / norm, dy / norm
    px, py = -dy, dx
    draw.polygon(
        [
            (ox + dx * 12, oy + dy * 12),
            (ox - dx * 6 + px * 6, oy - dy * 6 + py * 6),
            (ox - dx * 6 - px * 6, oy - dy * 6 - py * 6),
        ],
        fill=(255, 255, 255),
    )


def render_discrete_path(
    *,
    color: np.ndarray,
    sim: Any,
    reference: Sequence[Sequence[float]],
    search_points: Sequence[Sequence[float]],
    exec_trace: Sequence[Sequence[float]],
    goal: Sequence[float],
    search_reached: bool,
    exec_reached: bool,
    failed_hop: int | None,
    truncated_hops: Sequence[int],
    missed_hops: Sequence[int],
    search_remaining_m: float,
    exec_remaining_m: float,
    mark_exec: bool,
    ne_steps: float = math.inf,
    ne_band: int | None = None,
    steps: int = 0,
    min_remaining_m: float = math.inf,
    font: ImageFont.ImageFont | None = None,
) -> Image.Image:
    """黄线是搜索路径，橙线是执行轨迹。START / END / EXEC 标在真实落点上。"""

    pen = font or label_font()
    shape = color.shape[:2]
    base = Image.fromarray(np.array(color, copy=True))
    draw = ImageDraw.Draw(base)
    crop: list[tuple[int, int]] = []

    def pixel(point: Sequence[float]) -> tuple[int, int]:
        _cell, xy = _project(sim, shape, point)
        crop.append(xy)
        return xy

    reference_px = [pixel(point) for point in reference]
    for left, right in zip(reference_px, reference_px[1:]):
        draw.line([left, right], fill=_BLUE, width=2)
    search_px = [pixel(point) for point in search_points]
    for left, right in zip(search_px, search_px[1:]):
        draw.line([left, right], fill=_YELLOW, width=4)
    for index, xy in enumerate(search_px):
        _dot(draw, xy, index, _YELLOW, radius=6, font=pen)
    exec_px = [pixel(point) for point in exec_trace]
    shifted = [(xy[0] + 4, xy[1] + 4) for xy in exec_px]
    crop.extend(shifted)
    for left, right in zip(shifted, shifted[1:]):
        draw.line([left, right], fill=_ORANGE, width=3)
    goal_px = pixel(goal)
    gx, gy = goal_px
    draw.ellipse([gx - 9, gy - 9, gx + 9, gy + 9], outline=_CYAN, width=3)
    if search_px:
        _tag(draw, search_px[0], "START", _GREEN, font=pen, below=True)
        _tag(draw, search_px[-1], "END", _RED, font=pen, below=False)
        crop.append((search_px[0][0] + 110, search_px[0][1] + LABEL_PX))
        crop.append((search_px[-1][0] + 90, search_px[-1][1] - LABEL_PX))
    if mark_exec and exec_px:
        _tag(draw, exec_px[-1], "EXEC", _ORANGE, font=pen, below=True)
        crop.append((exec_px[-1][0] + 90, exec_px[-1][1] + LABEL_PX))
    image = _crop(base, crop)
    return _with_banner(
        image,
        _path_banner(
            search_reached=search_reached,
            exec_reached=exec_reached,
            failed_hop=failed_hop,
            truncated_hops=truncated_hops,
            missed_hops=missed_hops,
            search_remaining_m=search_remaining_m,
            exec_remaining_m=exec_remaining_m,
            ne_steps=ne_steps,
            ne_band=ne_band,
            steps=steps,
            min_remaining_m=min_remaining_m,
        ),
        pen,
    )


def _tag(
    draw: ImageDraw.ImageDraw,
    pixel: tuple[int, int],
    text: str,
    fill: tuple[int, int, int],
    *,
    font: ImageFont.ImageFont,
    below: bool,
) -> None:
    x, y = pixel
    draw.ellipse([x - 8, y - 8, x + 8, y + 8], fill=fill, outline=(0, 0, 0))
    offset = 6 if below else -LABEL_PX
    draw.text((x + 12, y + offset), text, font=font, fill=fill, stroke_width=3, stroke_fill=(0, 0, 0))


def _path_banner(
    *,
    search_reached: bool,
    exec_reached: bool,
    failed_hop: int | None,
    truncated_hops: Sequence[int],
    missed_hops: Sequence[int],
    search_remaining_m: float,
    exec_remaining_m: float,
    ne_steps: float = math.inf,
    ne_band: int | None = None,
    steps: int = 0,
    min_remaining_m: float = math.inf,
) -> str:
    collide = "-" if failed_hop is None else str(failed_hop)
    trunc = ",".join(str(index) for index in truncated_hops) or "-"
    miss = ",".join(str(index) for index in missed_hops) or "-"
    return (
        "yellow=search orange=exec  "
        f"search={'yes' if search_reached else 'no'} exec={'yes' if exec_reached else 'no'} "
        f"collide={collide} trunc={trunc} miss={miss} "
        f"search_left={_meters(search_remaining_m)} exec_left={_meters(exec_remaining_m)} "
        f"band={'-' if ne_band is None else ne_band} steps={steps} min_ne={_meters(min_remaining_m)}"
    )


def _meters(value: float) -> str:
    if not math.isfinite(float(value)):
        return "inf"
    return f"{float(value):.1f}"


def _text_width(font: ImageFont.ImageFont, text: str) -> int:
    if hasattr(font, "getlength"):
        return int(font.getlength(text))
    box = font.getbbox(text)
    return int(box[2] - box[0])


def _with_banner(image: Image.Image, text: str, font: ImageFont.ImageFont) -> Image.Image:
    width = max(image.width, _text_width(font, text) + 16)
    bar = LABEL_PX + 12
    canvas = Image.new("RGB", (width, image.height + bar), (255, 255, 255))
    canvas.paste(image, (0, bar))
    ImageDraw.Draw(canvas).text((8, 4), text, font=font, fill=(0, 0, 0))
    return canvas


def _crop(image: Image.Image, points: Sequence[tuple[int, int]], pad: int = 48) -> Image.Image:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    left = max(0, min(xs) - pad)
    upper = max(0, min(ys) - pad)
    right = min(image.width, max(xs) + pad + LABEL_PX * 2)
    lower = min(image.height, max(ys) + pad)
    if right - left < 160:
        extra = (160 - (right - left)) // 2
        left = max(0, left - extra)
        right = min(image.width, right + extra)
    if lower - upper < 160:
        extra = (160 - (lower - upper)) // 2
        upper = max(0, upper - extra)
        lower = min(image.height, lower + extra)
    return image.crop((left, upper, max(left + 1, right), max(upper + 1, lower)))
