"""专家标签：前瞻点、1 米停止、弧长子句。不启动 Habitat。"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentdecision.dagger.expert import (
    clause_index_at_arc,
    closest_arc,
    euclidean,
    label_pose,
    on_last_clause_near_goal,
    path_distance,
    point_at_arc,
)


class ExpertLabelTest(unittest.TestCase):
    def test_lookahead_is_one_meter_along_the_path(self) -> None:
        locations = [(0.0, 0.0, z) for z in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 2.0)]
        self.assertAlmostEqual(closest_arc(locations, (0.0, 0.0, 0.1)), 0.1, places=5)
        ahead = point_at_arc(locations, 1.1)
        self.assertAlmostEqual(ahead[2], 1.1, places=5)

    def test_stop_inside_one_meter(self) -> None:
        locations = [(0.0, 0.0, 0.0), (0.0, 0.0, 3.0)]
        label = label_pose(
            locations=locations,
            agent=(0.0, 0.0, 2.2),
            goal=(0.0, 0.0, 3.0),
            worlds=[(0, (0.0, 0.0, 3.0))],
            instruction="Go to the hall. Stop.",
            geodesic=euclidean,
            include_clause=True,
        )
        self.assertTrue(label.stop)
        self.assertIsNone(label.index)
        self.assertLessEqual(label.goal_distance_m, 1.0)

    def test_nearest_geodesic_candidate(self) -> None:
        def geodesic(left, right):
            # 穿墙的近点被拉长，正前方的远点更短。
            if abs(left[0]) > 0.5:
                return 10.0
            return euclidean(left, right)

        locations = [(0.0, 0.0, z) for z in (0.0, 1.0, 2.0)]
        label = label_pose(
            locations=locations,
            agent=(0.0, 0.0, 0.0),
            goal=(0.0, 0.0, 2.0),
            worlds=[(4, (1.0, 0.0, 1.0)), (1, (0.0, 0.0, 1.0))],
            instruction="Walk ahead.",
            geodesic=geodesic,
            include_clause=False,
        )
        self.assertFalse(label.stop)
        self.assertEqual(label.index, 1)

    def test_short_path_is_not_on_the_last_clause_at_the_stop_radius(self) -> None:
        locations = [(0.0, 0.0, z * 0.25) for z in range(5)]
        goal = locations[-1]
        self.assertFalse(on_last_clause_near_goal(locations, goal, 4))
        self.assertTrue(on_last_clause_near_goal(locations, goal, 1))
        self.assertEqual(clause_index_at_arc(0.9, 1.0, 4), 3)

    def test_stop_radius_can_be_widened_to_1_5m(self) -> None:
        locations = [(0.0, 0.0, 0.0), (0.0, 0.0, 5.0)]
        agent = (0.0, 0.0, 3.7)
        shared = dict(
            locations=locations,
            agent=agent,
            goal=(0.0, 0.0, 5.0),
            worlds=[(0, (0.0, 0.0, 4.5))],
            instruction="Stop at the end.",
            geodesic=euclidean,
            include_clause=True,
        )
        self.assertFalse(label_pose(**shared).stop)
        self.assertTrue(label_pose(**shared, stop_m=1.5).stop)

    def test_off_path_recovers_toward_the_goal(self) -> None:
        locations = [(0.0, 0.0, z) for z in (0.0, 5.0, 10.0)]
        self.assertGreater(path_distance(locations, (4.0, 0.0, 0.0)), 1.0)

        def geodesic(left, right):
            # 人在墙外时，测地距离被拉长；回到折线上的点不受影响。
            if abs(left[0]) > 2.0 or abs(right[0]) > 2.0:
                return 50.0
            return euclidean(left, right)

        label = label_pose(
            locations=locations,
            agent=(4.0, 0.0, 0.0),
            goal=(0.0, 0.0, 10.0),
            worlds=[(0, (4.0, 0.0, 0.0)), (1, (0.0, 0.0, 5.0))],
            instruction="Follow the hall. Stop at the end.",
            geodesic=geodesic,
            include_clause=True,
            off_path_m=1.0,
        )
        self.assertFalse(label.stop)
        self.assertEqual(label.index, 1)
        self.assertEqual(label.clause, "continue")

    def test_long_path_is_on_the_last_clause_within_one_meter(self) -> None:
        locations = [(0.0, 0.0, z * 0.25) for z in range(40)]
        self.assertTrue(on_last_clause_near_goal(locations, locations[-1], 3))
        self.assertAlmostEqual(math.dist((0, 0), (0, 1)), 1.0)


if __name__ == "__main__":
    unittest.main()
