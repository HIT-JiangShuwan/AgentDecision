"""Map CWP markers and AgentDecision IDs to PanoVLN observations."""

from __future__ import annotations

import copy
import math
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .candidates import coerce_points
VISUAL_INSTRUCTIONS = (
    "The current panoramic image shows CWP waypoint candidates as numbered markers. "
    "Each numbered option refers to the same number on the image; markers are approximate ground-plane projections "
    "and may be shifted at the image edges to remain visible. "
    "STOP is a separate choice and has no image marker."
)


def project_ground_marker(distance: float, angle_ccw: float, width: int, height: int,
                          sensor_height: float = 1.25) -> tuple[float, float]:
    if not all(math.isfinite(value) for value in (distance, angle_ccw, sensor_height)):
        raise ValueError("Projection inputs must be finite")
    if distance <= 0 or sensor_height <= 0 or width <= 0 or height <= 0:
        raise ValueError("Projection dimensions, distance and sensor height must be positive")
    longitude = (-angle_ccw + math.pi) % (2 * math.pi) - math.pi
    return ((0.5 + longitude / (2 * math.pi)) * width,
            (0.5 + math.atan2(sensor_height, distance) / math.pi) * height)


def annotate_panorama(image: Image.Image, points: list[Any], *, sensor_height: float = 1.25,
                      bottom_crop_degrees: float = 20.0) -> tuple[Image.Image, list[dict[str, Any]]]:
    if not 0 <= bottom_crop_degrees < 90:
        raise ValueError("Invalid panorama bottom crop")
    result = image.convert("RGB").copy()
    width, height = result.size
    draw = ImageDraw.Draw(result)
    radius = max(12, round(width * 0.016))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(16, round(radius * 1.4)))
    except OSError:
        font = ImageFont.load_default()
    bottom = height - round(height * bottom_crop_degrees / 180.0)
    markers = []
    for point in coerce_points(points):
        x, y = project_ground_marker(point.distance_m, point.angle_ccw_rad, width, height, sensor_height)
        display_x = max(radius + 2, min(x, width - radius - 3))
        display_y = min(y, bottom - radius - 4)
        label = str(point.index + 1)
        draw.ellipse((display_x - radius, display_y - radius, display_x + radius, display_y + radius),
                     fill=(255, 215, 0), outline=(0, 0, 0), width=max(2, radius // 7))
        draw.text((display_x, display_y), label, font=font, fill=(0, 0, 0), anchor="mm")
        markers.append({"label": label, "cwp_index": point.index,
                        "projected_xy": [round(x, 2), round(y, 2)],
                        "display_xy": [round(display_x, 2), round(display_y, 2)],
                        "shifted_for_seam": display_x != x,
                        "clipped_for_model_crop": display_y != y})
    return result, markers


def visual_request(request: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    result = copy.deepcopy(request)
    question = result["questions"]["waypoint"]
    criteria = question["criteria"]
    translation = {}
    visual_criteria = {}
    for key, value in criteria.items():
        label = "STOP" if key == "stop" else str(int(key) + 1)
        if label in translation:
            raise ValueError("Duplicate visual candidate label")
        translation[label] = key
        visual_criteria[label] = value if key == "stop" else f"Image marker {label}. {value}"
    if "STOP" not in translation:
        raise ValueError("STOP is required")
    question["instructions"] = str(question.get("instructions", "")) + " " + VISUAL_INSTRUCTIONS
    question["criteria"] = visual_criteria
    return result, translation


class VisualChoiceModel:
    def __init__(self, worker: Any):
        self.worker = worker
        self.last_request = None
        self.last_translation = None
        self.rgb_history = []

    def predict(self, request: dict[str, Any]) -> dict[str, Any]:
        self.last_request, self.last_translation = visual_request(request)
        self.last_request["panovln_rgb_history"] = list(self.rgb_history)
        result = copy.deepcopy(self.worker.predict(self.last_request))
        answer = result.get("answers", {}).get("waypoint")
        if answer is not None:
            if "probabilities" in answer:
                probabilities = answer["probabilities"]
                if set(probabilities) != set(self.last_translation):
                    raise ValueError("Visual choice probability keys do not match candidates")
                answer["probabilities"] = {self.last_translation[key]: value for key, value in probabilities.items()}
            for field in ("choice", "decision"):
                answer[field] = self.last_translation[answer[field]]
        return result
