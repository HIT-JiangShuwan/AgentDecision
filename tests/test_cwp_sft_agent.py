"""SFT harness：选项键 0/1/2/3/stop 与 A/B/C/D/E 往返一致。"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentdecision.cwp_sft_agent import (  # noqa: E402
    ANSWER_SYMBOLS,
    CWP_WAYPOINT,
    build_sft_request,
    mapping_record,
    reverse_symbol_map,
    symbol_map,
)
from agentdecision.schema import FeasibilityPoint  # noqa: E402


def _point(index: int, distance: float, deg: float) -> FeasibilityPoint:
    import math

    angle = math.radians(deg)
    return FeasibilityPoint(
        index=index,
        distance_m=distance,
        angle_ccw_rad=angle,
        forward_m=distance,
        left_m=0.0,
        score=0.1,
        angle_idx=0,
        dist_idx=0,
        view_idx=0,
    )


class CwpSftHarnessTest(unittest.TestCase):
    def test_zero_to_three_maps_to_abcd(self) -> None:
        points = [_point(index, 1.0, 0.0) for index in range(4)]
        request = build_sft_request(
            instruction="Go to the kitchen.",
            step=0,
            history=[],
            points=points,
            image_path="/tmp/frame.jpg",
        )
        criteria = request["questions"]["waypoint"]["criteria"]
        self.assertEqual(list(criteria), ["0", "1", "2", "3", "stop"])
        self.assertEqual(list(request["questions"]), ["waypoint"])
        self.assertEqual(request["questions"]["waypoint"]["instructions"], CWP_WAYPOINT)
        self.assertEqual(symbol_map(criteria), {"0": "A", "1": "B", "2": "C", "3": "D", "stop": "E"})
        self.assertEqual(reverse_symbol_map(criteria)["C"], "2")
        fake = {
            "answers": {
                "waypoint": {
                    "choice": "2",
                    "decision": "2",
                    "probabilities": {key: 0.2 for key in criteria},
                }
            }
        }
        record = mapping_record(request, fake)
        self.assertEqual(record["choice_symbol"], "C")
        self.assertEqual(record["backward"]["C"], "2")

    def test_training_jsonl_label_zero_is_a(self) -> None:
        train = Path("/data/yinxin/AgentDecision/data_train/val_unseen/cwp_sft.jsonl")
        row = json.loads(train.read_text(encoding="utf-8").splitlines()[0])
        criteria = row["questions"]["waypoint"]["criteria"]
        self.assertEqual(list(row["questions"]), ["waypoint"])
        forward = {key: ANSWER_SYMBOLS[index] for index, key in enumerate(criteria)}
        self.assertEqual(forward[str(row["targets"]["waypoint"]["label"])], "A")
        self.assertEqual(row["questions"]["waypoint"]["instructions"], CWP_WAYPOINT)

    def test_pano_replace_uses_single_image(self) -> None:
        points = [_point(0, 1.0, 0.0)]
        previous = os.environ.get("JEV_PANO")
        os.environ["JEV_PANO"] = "replace"
        try:
            request = build_sft_request(
                instruction="Go.",
                step=0,
                history=[],
                points=points,
                image_path="/tmp/pano.jpg",
            )
        finally:
            if previous is None:
                os.environ.pop("JEV_PANO", None)
            else:
                os.environ["JEV_PANO"] = previous
        self.assertEqual(request["images"], ["/tmp/pano.jpg"])
        self.assertIn("360-degree", request["questions"]["waypoint"]["instructions"])
        self.assertNotIn("Picture 2", request["questions"]["waypoint"]["instructions"])


if __name__ == "__main__":
    unittest.main()
