"""CWP 离散路径搜索和执行回放。不启动 Habitat。"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentdecision.dagger.export_select import arrival_forward, match_peak, match_peak_snapped, peak_by_id, peak_by_spec, waypoint_request
from agentdecision.dagger.discrete_search import (
    PeakChoice,
    Pose,
    StepEffect,
    assign_episodes,
    build_record,
    drop_colliding_edge,
    episode_key,
    exec_within,
    horizontal,
    load_only_keys,
    merge_split,
    split_outcomes,
    path_length,
    replay_path,
    search_discrete,
    search_execute_loop,
    task_key,
)
from agentdecision.waypoint_exec import FORWARD


def geo(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    return horizontal(left, right)


class _Episode:
    def __init__(self, scene: str, episode_id: int) -> None:
        self.scene_id = f"mp3d/{scene}/{scene}.glb"
        self.episode_id = episode_id


class _Walker:
    def __init__(self, collide_at: int | None = None) -> None:
        self.position = (0.0, 0.0, 0.0)
        self.forward = (0.0, 0.0, 1.0)
        self.calls = 0
        self.collide_at = collide_at

    def step(self, actions: list[int]) -> StepEffect:
        self.calls += 1
        if self.collide_at is not None and self.calls >= self.collide_at:
            return StepEffect(self.position, self.forward, True, 0.0, False)
        moved = 0.0
        for action in actions:
            if action == FORWARD:
                self.position = (self.position[0], self.position[1], self.position[2] + 0.25)
                moved += 0.25
        return StepEffect(self.position, self.forward, False, moved, False)


class DiscreteSearchTest(unittest.TestCase):
    def test_reaches_goal_and_rejects_blocked_shortcut(self) -> None:
        goal = (0.0, 0.0, 4.0)

        def distance(left, right):
            ends = sorted((left[2], right[2]))
            if ends[0] < 0.05 and abs(ends[1] - 3.9) < 0.05:
                return horizontal(left, right) * 10
            return horizontal(left, right)

        def candidates(pose: Pose):
            points = []
            if pose.position[2] < 0.05:
                points.append((0.0, 0.0, 3.9))
            if pose.position[2] < 3.0:
                points.append((0.0, 0.0, pose.position[2] + 1.0))
            return points

        found = search_discrete(Pose((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), goal, candidates, distance)
        self.assertTrue(found.reached)
        self.assertEqual(len(found.positions), 4)
        self.assertEqual(found.expansions, 4)
        self.assertFalse(any(abs(point[2] - 3.9) < 0.05 for point in found.positions))
        self.assertLessEqual(found.remaining_m, 1.5)
        self.assertTrue(found.entered_5m)

    def test_expansion_budget_caps_cwp_calls(self) -> None:
        calls: list[float] = []

        def candidates(pose: Pose):
            calls.append(pose.position[2])
            return [(0.0, 0.0, pose.position[2] + 1.0)]

        found = search_discrete(
            Pose((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            (0.0, 0.0, 20.0),
            candidates,
            geo,
            max_expansions=3,
        )
        self.assertEqual(found.expansions, 3)
        self.assertEqual(len(calls), 3)
        self.assertFalse(found.reached)

    def test_backtracks_out_of_a_dead_end(self) -> None:
        seen: list[tuple[float, float]] = []

        def candidates(pose: Pose):
            key = (round(pose.position[0], 1), round(pose.position[2], 1))
            seen.append(key)
            if key == (0.0, 0.0):
                return [(0.0, 0.0, 4.0), (1.0, 0.0, 0.0)]
            if key == (1.0, 0.0):
                return [(1.0, 0.0, 5.0)]
            return []

        found = search_discrete(
            Pose((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            (0.0, 0.0, 6.0),
            candidates,
            geo,
        )
        self.assertIn((0.0, 4.0), seen)
        self.assertLessEqual(found.min_remaining_m, 1.5)
        self.assertTrue(found.entered_5m)
        self.assertTrue(found.reached)
        self.assertAlmostEqual(found.positions[-1][2], 5.0, places=5)

    def test_tighter_ne_band_beats_fewer_steps(self) -> None:
        def candidates(pose: Pose):
            z = round(pose.position[2], 1)
            if z == 0.0:
                return [(0.0, 0.0, 3.0), (0.0, 0.0, 1.0)]
            if z == 1.0:
                return [(0.0, 0.0, 2.0)]
            if z == 2.0:
                return [(0.0, 0.0, 3.0)]
            if z == 3.0:
                return [(0.0, 0.0, 5.2)]
            return []

        found = search_discrete(
            Pose((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            (0.0, 0.0, 6.0),
            candidates,
            geo,
        )
        self.assertEqual(found.ne_band, 1)
        self.assertAlmostEqual(found.remaining_m, 0.8, places=5)
        self.assertGreater(found.steps, 1)

    def test_expanded_cell_is_not_expanded_again(self) -> None:
        calls: list[float] = []

        def candidates(pose: Pose):
            z = round(pose.position[2], 1)
            calls.append(z)
            if z == 0.0:
                return [(0.0, 0.0, 0.6), (0.0, 0.0, 2.0)]
            if z in (0.6, 2.0):
                return [(0.0, 0.0, z + 1.0 if z == 2.0 else 2.0)]
            return []

        found = search_discrete(
            Pose((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            (0.0, 0.0, 4.0),
            candidates,
            geo,
        )
        self.assertTrue(found.reached)
        self.assertEqual(calls.count(2.0), 1)

    def test_collision_splits_search_and_exec(self) -> None:
        def candidates(pose: Pose):
            z = pose.position[2]
            if z < 0.1:
                return [(0.0, 0.0, 1.0)]
            if 0.9 < z < 1.1:
                return [(0.0, 0.0, 2.6)]
            return []

        start = Pose((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        goal = (0.0, 0.0, 4.0)
        found = search_discrete(start, goal, candidates, geo)
        walker = _Walker(collide_at=2)
        replay = replay_path(start, found.positions[1:], goal, walker.step, geo)
        record = build_record(found, replay)
        self.assertTrue(record["search_reached"])
        self.assertFalse(record["exec_reached"])
        self.assertTrue(record["collided"])
        self.assertEqual(replay.failed_hop, 1)
        self.assertTrue(replay.hops[1].collided)
        blocked: set[tuple[int, int]] = set()
        nxt = drop_colliding_edge(found, replay.failed_hop, blocked)
        self.assertIsNotNone(nxt)
        assert nxt is not None
        self.assertNotEqual(nxt.positions, found.positions)
        self.assertLess(nxt.steps, found.steps)
        self.assertEqual(walker.calls, 2)
        self.assertFalse(replay.hops[0].collided)
        self.assertTrue(replay.hops[1].collided)
        self.assertGreater(record["end_gap_m"], 0.3)

    def test_closed_loop_walks_one_meter_then_searches_again(self) -> None:
        calls: list[float] = []
        walker = _Walker()

        def candidates(pose: Pose):
            calls.append(round(pose.position[2], 2))
            return [(0.0, 0.0, pose.position[2] + 3.0)]

        found, replay = search_execute_loop(
            Pose((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            (0.0, 0.0, 3.0),
            candidates,
            walker.step,
            geo,
            max_steps=10,
            hop_m=1.0,
            stop_m=1.5,
        )
        self.assertGreaterEqual(len(calls), 2)
        self.assertAlmostEqual(calls[0], 0.0)
        self.assertAlmostEqual(calls[1], 1.0, places=5)
        self.assertTrue(replay.hops[0].truncated)
        self.assertEqual(replay.hops[0].chunks, 1)
        self.assertAlmostEqual(replay.hops[0].actual[2], 1.0, places=5)
        self.assertTrue(found.reached)
        self.assertTrue(replay.reached)
        self.assertEqual(found.expansions, 2)

    def test_closed_loop_respects_max_steps(self) -> None:
        def candidates(pose: Pose):
            return [(0.0, 0.0, pose.position[2] + 1.0)]

        found, replay = search_execute_loop(
            Pose((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            (0.0, 0.0, 20.0),
            candidates,
            _Walker().step,
            geo,
            max_steps=2,
            hop_m=1.0,
            stop_m=0.1,
        )
        self.assertEqual(found.expansions, 2)
        self.assertFalse(found.reached)
        self.assertEqual(len(replay.hops), 2)

    def test_closed_loop_uses_cwp_polar_d_like_eval(self) -> None:
        walker = _Walker()

        def candidates(pose: Pose):
            ahead = (0.0, 0.0, pose.position[2] + 2.0)
            return [PeakChoice(ahead, 0, {"i": 0, "d": 0.5, "deg": 0.0}, ahead)]

        found, replay = search_execute_loop(
            Pose((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            (0.0, 0.0, 6.0),
            candidates,
            walker.step,
            geo,
            max_steps=1,
            hop_m=1.0,
            stop_m=0.1,
        )
        self.assertEqual(found.expansions, 1)
        self.assertAlmostEqual(replay.hops[0].actual[2], 0.5, places=5)
        self.assertFalse(replay.hops[0].truncated)

    def test_long_hop_is_split_into_meter_chunks(self) -> None:
        start = Pose((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        goal = (0.0, 0.0, 3.0)
        replay = replay_path(start, [goal], goal, _Walker().step, geo)
        self.assertEqual(len(replay.hops), 1)
        hop = replay.hops[0]
        self.assertTrue(hop.truncated)
        self.assertEqual(hop.chunks, 3)
        self.assertLess(hop.shortfall_m, 0.05)
        self.assertFalse(hop.missed)
        self.assertTrue(replay.reached)
        self.assertAlmostEqual(replay.end[2], 3.0, places=5)

    def test_unreachable_goal_is_not_reached(self) -> None:
        def blocked(_left, _right):
            return math.inf

        def candidates(_pose: Pose):
            return [(0.0, 0.0, 1.0)]

        found = search_discrete(
            Pose((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            (0.0, 0.0, 5.0),
            candidates,
            blocked,
        )
        self.assertFalse(found.reached)
        self.assertEqual(found.positions, ((0.0, 0.0, 0.0),))
        self.assertEqual(found.expansions, 1)
        self.assertFalse(found.entered_5m)

    def test_path_length_comes_from_find_path(self) -> None:
        class _Path:
            geodesic_distance = None

        class _Finder:
            def geodesic_distance(self, _start, _end):
                raise AssertionError("不应再调用 pathfinder.geodesic_distance")

            def find_path(self, path) -> bool:
                path.geodesic_distance = 7.11
                return True

        self.assertAlmostEqual(path_length(_Finder(), _Path()), 7.11, places=5)

    def test_missing_path_is_infinite(self) -> None:
        class _Path:
            geodesic_distance = math.inf

        class _Finder:
            def find_path(self, _path) -> bool:
                return False

        self.assertTrue(math.isinf(path_length(_Finder(), _Path())))

    def test_api_error_is_not_treated_as_unreachable(self) -> None:
        class _Finder:
            def find_path(self, _path):
                raise AttributeError("PathFinder 没有 geodesic_distance")

        with self.assertRaises(AttributeError):
            path_length(_Finder(), object())

    def test_same_start_goal_and_scene_share_a_task_key(self) -> None:
        forward = (0.0, 0.0, 1.0)
        start = (1.0, 0.127, 2.0)
        goal = (3.0, 0.127, 4.0)
        same = task_key("2azQ1b91cZZ", (1.0004, 0.127, 2.0), goal, forward)
        self.assertEqual(task_key("2azQ1b91cZZ", start, goal, forward), same)
        self.assertNotEqual(task_key("2azQ1b91cZZ", start, (9.0, 0.127, 4.0), forward), same)
        self.assertNotEqual(task_key("EU6Fwq7SyZv", start, goal, forward), same)
        self.assertNotEqual(task_key("2azQ1b91cZZ", start, goal, (1.0, 0.0, 0.0)), same)

    def test_scenes_stay_together_across_ranks(self) -> None:
        episodes = [
            _Episode("a", 0),
            _Episode("a", 1),
            _Episode("b", 0),
            _Episode("c", 0),
            _Episode("d", 0),
        ]
        rank0 = assign_episodes(episodes, rank=0, world_size=2, limit=None, finished={"a_0"})
        self.assertEqual([episode_key(episode) for episode in rank0], ["a_1", "c_0"])
        limited = assign_episodes(episodes, rank=0, world_size=2, limit=1, finished={"a_0"})
        self.assertEqual([episode_key(episode) for episode in limited], ["a_1"])
        rank1 = assign_episodes(episodes, rank=1, world_size=2, limit=None, finished=set())
        self.assertEqual([episode_key(episode) for episode in rank1], ["b_0", "d_0"])

    def test_merge_counts_search_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = root / "val_unseen"
            shard0 = split / "shard-0"
            shard1 = split / "shard-1"
            shard0.mkdir(parents=True)
            shard1.mkdir(parents=True)
            first = {
                "scene_id": "sceneA",
                "episode_id": 1,
                "search_reached": True,
                "exec_reached": False,
                "entered_5m": True,
                "collided": False,
            }
            later = {
                "scene_id": "sceneA",
                "episode_id": 1,
                "search_reached": True,
                "exec_reached": True,
                "entered_5m": True,
                "collided": False,
            }
            gap = {
                "scene_id": "sceneA",
                "episode_id": 2,
                "search_reached": True,
                "exec_reached": False,
                "entered_5m": True,
                "collided": True,
                "failed_hop": 1,
            }
            miss = {
                "scene_id": "sceneB",
                "episode_id": 3,
                "search_reached": False,
                "exec_reached": False,
                "entered_5m": False,
                "collided": False,
                "min_remaining_m": 6.2,
            }
            (shard0 / "paths.jsonl").write_text(
                json.dumps(first) + "\n" + json.dumps(gap) + "\n" + json.dumps(miss) + "\n",
                encoding="utf-8",
            )
            (shard1 / "paths.jsonl").write_text(json.dumps(later) + "\n", encoding="utf-8")
            stats = merge_split(root, "val_unseen")
            self.assertEqual(stats["episodes"], 3)
            self.assertEqual(stats["search_only"], 1)
            self.assertEqual(stats["search_reached_count"], 2)
            self.assertEqual(stats["exec_reached_count"], 1)
            self.assertTrue(math.isclose(stats["search_reached"], 2 / 3, abs_tol=1e-4))
            rows = [json.loads(line) for line in (split / "paths.jsonl").read_text(encoding="utf-8").splitlines()]
            by_id = {int(row["episode_id"]): row for row in rows}
            self.assertTrue(by_id[1]["exec_reached"])
            self.assertEqual(stats["outside_5m"], 1)
            self.assertEqual(stats["collisions"], 1)
            outside = [json.loads(line) for line in (split / "outside_5m.jsonl").read_text(encoding="utf-8").splitlines()]
            collided = [json.loads(line) for line in (split / "collisions.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["episode_id"] for row in outside], [3])
            self.assertEqual([row["episode_id"] for row in collided], [2])
            self.assertTrue((split / "summary.json").is_file())

    def test_outcomes_split_success_from_any_failure(self) -> None:
        rows = [
            {"search_reached": True, "exec_reached": True},
            {"search_reached": True, "exec_reached": False},
            {"search_reached": False, "exec_reached": False},
        ]
        success, failure = split_outcomes(rows)
        self.assertEqual(len(success), 1)
        self.assertEqual(len(failure), 2)

    def test_only_keys_keep_failure_rows_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "failure.jsonl"
            path.write_text(
                "\n".join(
                    [
                        json.dumps({"scene_id": "a", "episode_id": 1}),
                        json.dumps({"scene_id": "a", "episode_id": 1}),
                        json.dumps({"scene_id": "b", "episode_id": 2}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertEqual(load_only_keys(path), [("a", 1), ("b", 2)])

    def test_exec_within_requires_both_success_and_remaining(self) -> None:
        self.assertTrue(exec_within({"search_reached": True, "exec_reached": True, "exec_remaining_m": 2.2, "reused_from": 1}))
        self.assertTrue(exec_within({"search_reached": True, "exec_reached": True, "exec_remaining_m": 3.0}))
        self.assertFalse(exec_within({"search_reached": True, "exec_reached": True, "exec_remaining_m": 3.01}))
        self.assertFalse(exec_within({"search_reached": True, "exec_reached": False, "exec_remaining_m": 1.0}))
        self.assertFalse(exec_within({"search_reached": False, "exec_reached": True, "exec_remaining_m": 1.0}))
        self.assertFalse(exec_within({"search_reached": True, "exec_reached": True, "exec_remaining_m": None}))

    def test_sample_weight_is_ne_and_stays_out_of_state(self) -> None:
        sample = waypoint_request(
            instruction="go",
            step=0,
            history=[],
            points=[],
            image_name="0000001.jpg",
            label="stop",
            sample_id="cwp_0000001",
            ne=1.25,
        )
        self.assertEqual(sample["ne"], 1.25)
        self.assertEqual(sample["weight"], 1.25)
        self.assertNotIn("ne", sample["state"])
        self.assertNotIn("weight", sample["state"])

    def test_arrival_forward_matches_search_heading(self) -> None:
        points = [(0.0, 0.1, 0.0), (0.0, 0.1, 2.0), (3.0, 0.1, 2.0)]
        start = (0.0, 0.0, 1.0)
        self.assertEqual(arrival_forward(points, 0, start), start)
        self.assertEqual(arrival_forward(points, 1, start), (0.0, 0.0, 1.0))
        self.assertEqual(arrival_forward(points, 2, start), (1.0, 0.0, 0.0))

    def test_search_keeps_the_cwp_peak_id(self) -> None:
        spec = {"i": 4, "d": 2.25, "deg": 0.0}

        def candidates(pose: Pose):
            if pose.position[2] < 0.1:
                return [
                    PeakChoice((0.0, 0.0, 2.0), 4, spec, (0.0, 0.0, 2.25)),
                    PeakChoice((2.0, 0.0, 0.0), 1, {"i": 1, "d": 2.0, "deg": 90.0}, (2.0, 0.0, 0.0)),
                ]
            return []

        found = search_discrete(Pose((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), (0.0, 0.0, 3.0), candidates, geo)
        self.assertEqual(found.peak_ids[0], None)
        self.assertEqual(found.peak_ids[1], 4)
        self.assertIsNone(found.choices[0])
        self.assertEqual(found.choices[1], spec)
        self.assertEqual(found.positions[1], (0.0, 0.0, 2.0))
        self.assertEqual(found.commands[1], (0.0, 0.0, 2.25))
        record = build_record(found, replay_path(Pose((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), found.commands[1:], (0.0, 0.0, 3.0), _Walker().step, geo))
        self.assertEqual(record["peak_ids"], [None, 4])
        self.assertEqual(record["choices"], [None, spec])
        self.assertEqual(record["hops"][0]["target"], [0.0, 0.0, 2.25])

    def test_peak_by_spec_matches_the_ray(self) -> None:
        class _Peak:
            def __init__(self, index: int, distance: float, deg: float) -> None:
                self.index = index
                self.distance = distance
                self.deg = deg

            def compact(self) -> dict[str, float | int]:
                return {"i": self.index, "d": self.distance, "deg": self.deg}

        saved = [None, {"i": 4, "d": 2.25, "deg": 0.0}]
        same = peak_by_spec([_Peak(0, 2.25, 0.0), _Peak(4, 2.25, 0.0)], saved, 0)
        self.assertIsNotNone(same)
        assert same is not None
        self.assertEqual(same.index, 4)
        moved = peak_by_spec([_Peak(1, 2.25, 0.0)], saved, 0)
        self.assertIsNotNone(moved)
        assert moved is not None
        self.assertEqual(moved.index, 1)
        self.assertIsNone(peak_by_spec([_Peak(4, 2.25, 90.0)], saved, 0))

    def test_export_uses_saved_peak_id(self) -> None:
        class _Peak:
            def __init__(self, index: int) -> None:
                self.index = index

        chosen = peak_by_id([_Peak(0), _Peak(4)], [None, 4], 0)
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertEqual(chosen.index, 4)
        self.assertIsNone(peak_by_id([_Peak(0)], [None, 4], 0))

    def test_snapped_match_accepts_a_peak_the_raw_projection_misses(self) -> None:
        import numpy as np

        class _Peak:
            index = 1
            forward_m = 2.0
            left_m = 0.0

        class _Pathfinder:
            def snap_point(self, world: Any) -> Any:
                shifted = np.array(world, dtype=np.float64)
                shifted[2] += 0.4
                return shifted

            def is_navigable(self, point: Any) -> bool:
                return True

        class _Sim:
            pathfinder = _Pathfinder()

        origin = (0.0, 0.0, 0.0)
        forward = (0.0, 0.0, 1.0)
        target = (0.0, 0.0, 2.6)
        self.assertIsNone(match_peak([_Peak()], origin, forward, target))
        chosen = match_peak_snapped([_Peak()], origin, forward, target, _Sim())
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertEqual(chosen.index, 1)


if __name__ == "__main__":
    unittest.main()
