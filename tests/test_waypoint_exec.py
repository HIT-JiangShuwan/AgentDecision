"""离散路点动作：左侧目标左转，正前方只前进。"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentdecision.waypoint_exec import (
    FORWARD,
    LEFT,
    RIGHT,
    cap_forward_actions,
    forced_turn_actions,
    left_angle_rad,
    plan_waypoint_actions,
)


class WaypointExecTest(unittest.TestCase):
    def test_left_target_turns_left(self) -> None:
        forward = (0.0, 0.0, -1.0)
        origin = (0.0, 0.0, 0.0)
        world = (-2.0, 0.0, 0.0)
        self.assertGreater(left_angle_rad(forward, world), math.radians(80))
        actions = plan_waypoint_actions(forward, origin, world, 1.0)
        self.assertEqual(actions[:6], [LEFT] * 6)
        self.assertEqual(actions[6:], [FORWARD] * 4)

    def test_ahead_only_walks(self) -> None:
        actions = plan_waypoint_actions((0.0, 0.0, -1.0), (0.0, 0.0, 0.0), (0.0, 0.0, -2.0), 1.0)
        self.assertEqual(actions, [FORWARD] * 4)

    def test_right_target_turns_right(self) -> None:
        actions = plan_waypoint_actions((0.0, 0.0, -1.0), (1.0, 0.0, 3.0), (3.0, 0.0, 3.0), 0.25)
        self.assertEqual(actions[:6], [RIGHT] * 6)
        self.assertEqual(actions[-1], FORWARD)

    def test_forward_cap_and_forced_turn(self) -> None:
        actions = plan_waypoint_actions((0.0, 0.0, -1.0), (0.0, 0.0, 0.0), (0.0, 0.0, -3.0), 3.0)
        capped = cap_forward_actions(actions)
        self.assertEqual(capped, [FORWARD] * 4)
        self.assertEqual(forced_turn_actions(15.0), [LEFT] * 6)


if __name__ == "__main__":
    unittest.main()
