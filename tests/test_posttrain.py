"""后训练里不依赖 Habitat 的部分：留出、对齐、锚点、回报和混合。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentdecision.dagger.onpolicy import mix_equal
from agentdecision.rl.branch import anchor_score, group_advantages, select_anchors, split_quota
from agentdecision.memory import EpisodeMemory
from agentdecision.rl.holdout import HOLDOUT_SCENES, eligible, initial_pass_rate, split_rows, summarize
from agentdecision.rl.lock import align_episodes, agreement
from agentdecision.rl.probe import mcnemar, should_rollback
from agentdecision.rl.rollout import probability_gap, response_from_labels
from agentdecision.dagger.collect import scrub_request
from agentdecision.dagger.topdown import LABEL_PX, label_font
from agentdecision.dagger.merge_sft import keep_episode, parse_train_log, val_episode_key
from agentdecision.rl.pool import apply_reachable
from agentdecision.rl.snapshot import branch_reward, ne_bonus, ne_penalty, step_penalty


def _row(scene: str, episode: int, success: float, steps: int, limit: bool = False) -> dict:
    return {
        "scene_id": scene,
        "episode_id": episode,
        "success": success,
        "spl": success,
        "steps": steps,
        "step_limit": limit,
        "ne": 0.5 if success else 8.0,
    }


class PostTrainTest(unittest.TestCase):
    def test_holdout_scenes_are_the_three_named_ones(self) -> None:
        rows = [
            _row("EU6Fwq7SyZv", 1, 1, 20),
            _row("2azQ1b91cZZ", 2, 0, 500, True),
            _row("8194nk5LbLH", 3, 0, 30),
        ]
        parts = split_rows(rows)
        self.assertEqual({row["scene_id"] for row in parts["holdout"]}, {"EU6Fwq7SyZv", "8194nk5LbLH"})
        self.assertEqual(parts["train"][0]["scene_id"], "2azQ1b91cZZ")
        self.assertEqual(summarize(parts["holdout"])["wrong_stop"], 0.5)
        self.assertEqual(summarize(parts["train"])["timeout"], 1.0)
        self.assertIn("x8F5xyUWy9e", HOLDOUT_SCENES)

    def test_pass_rate_prior_is_inside_the_open_interval(self) -> None:
        self.assertTrue(eligible(initial_pass_rate(True)))
        self.assertTrue(eligible(initial_pass_rate(False)))
        self.assertFalse(eligible(0.0))
        self.assertFalse(eligible(1.0))

    def test_replay_alignment_requires_success_and_steps(self) -> None:
        base = [_row("a", 1, 1, 20), _row("a", 2, 0, 40)]
        replay = [_row("a", 1, 1, 21), _row("a", 2, 0, 40)]
        report = align_episodes(base, replay)
        self.assertEqual(report["matched"], 1)
        self.assertEqual(report["mismatches"][0]["episode_id"], 1)

    def test_agreement_threshold(self) -> None:
        self.assertEqual(agreement([{"match": True}] * 995 + [{"match": False}] * 5)["accepted"], 1.0)
        self.assertEqual(agreement([{"match": False}])["accepted"], 0.0)

    def test_training_rows_drop_episode_identity_and_pose(self) -> None:
        request = scrub_request({
            "state": {
                "instruction": "go",
                "clause": "go",
                "episode": "2azQ1b91cZZ_10",
                "scene_id": "2azQ1b91cZZ",
                "pose": {"x": 1.0, "y": 0.0, "z": 2.0},
            },
        })
        self.assertEqual(set(request["state"]), {"instruction"})

    def test_waypoint_labels_use_a_large_dejavu_font(self) -> None:
        font = label_font()
        self.assertEqual(font.size, LABEL_PX)
        self.assertGreaterEqual(LABEL_PX, 32)
        self.assertIn("DejaVuSans-Bold", str(font.path))

    def test_anchor_prefers_stop_near_goal_and_uncertainty(self) -> None:
        rows = [
            {"stop": False, "hold": False, "clause": "continue", "geo_m": 12.0, "gap": 0.9},
            {"stop": True, "hold": False, "clause": "done", "geo_m": 1.0, "gap": 0.05},
        ]
        self.assertGreater(anchor_score(rows[1]), anchor_score(rows[0]))
        self.assertEqual(select_anchors(rows, k=1), [1])

    def test_microbatch_matches_mean_gradient(self) -> None:
        import torch

        from agentdecision.rl.loss import dapo_loss

        torch.manual_seed(0)
        base = torch.randn(5)
        old = torch.randn(5)
        advantage = torch.randn(5)
        full = base.detach().clone().requires_grad_(True)
        loss, _ratio = dapo_loss(full, old, advantage)
        loss.backward()
        expected = full.grad.detach().clone()

        piece = base.detach().clone().requires_grad_(True)
        count = piece.shape[0]
        for index in range(count):
            loss_i, _ratio = dapo_loss(piece[index], old[index], advantage[index])
            (loss_i / count).backward()
        self.assertTrue(torch.allclose(piece.grad, expected))

    def test_flat_group_has_no_advantage(self) -> None:
        self.assertIsNone(group_advantages([0.2, 0.2, 0.2, 0.2]))
        self.assertEqual(group_advantages([0.0, 1.0]), [-0.5, 0.5])

    def test_reward_orders_success_above_failure_and_caps_penalties(self) -> None:
        self.assertGreater(ne_bonus(6.0), 0.0)
        self.assertEqual(ne_bonus(12.0), 0.0)
        self.assertGreater(ne_bonus(3.0), ne_bonus(5.0))
        self.assertGreater(ne_bonus(0.1), ne_bonus(3.0))
        self.assertEqual(ne_bonus(0.05), 1.0)
        self.assertEqual(ne_penalty(5.0), 0.0)
        self.assertAlmostEqual(ne_penalty(5.5), 0.01)
        self.assertAlmostEqual(ne_penalty(20.0), 0.80)
        self.assertAlmostEqual(ne_penalty(1e6), 0.80)
        self.assertEqual(step_penalty(350), 0.0)
        self.assertGreater(step_penalty(400), 0.0)
        self.assertAlmostEqual(step_penalty(500), 0.12)
        success = branch_reward(success=1.0, spl=0.0, geo_end_m=1.0, steps=500)
        failure = branch_reward(success=0.0, spl=0.0, geo_end_m=6.0, steps=10)
        self.assertGreater(success, failure)
        self.assertGreater(
            branch_reward(success=0.0, spl=0.0, geo_end_m=7.0, steps=10),
            branch_reward(success=0.0, spl=0.0, geo_end_m=10.0, steps=10),
        )
        self.assertGreater(
            branch_reward(success=1.0, spl=1.0, geo_end_m=1.0, steps=10),
            branch_reward(success=1.0, spl=0.5, geo_end_m=1.0, steps=10),
        )
        self.assertGreater(
            branch_reward(success=0.0, spl=0.0, geo_end_m=3.0, steps=10),
            branch_reward(success=0.0, spl=0.0, geo_end_m=5.0, steps=10),
        )
        self.assertGreater(
            branch_reward(success=0.0, spl=0.0, geo_end_m=2.0, steps=10, called_stop=True),
            branch_reward(success=0.0, spl=0.0, geo_end_m=2.0, steps=10, called_stop=False),
        )
        self.assertGreater(
            branch_reward(success=0.0, spl=0.0, geo_end_m=8.0, steps=10, geo_anchor_m=12.0),
            branch_reward(success=0.0, spl=0.0, geo_end_m=8.0, steps=10, geo_anchor_m=8.0),
        )

    def test_train_log_spans_and_stuck_episodes(self) -> None:
        episodes = parse_train_log("rank 0 steps=20 decisions=4 wrote=4\nrank 0 steps=500 decisions=40 wrote=44\n", 0)
        self.assertEqual(episodes[0]["start"], 0)
        self.assertEqual(episodes[1]["end"], 44)
        self.assertTrue(keep_episode(steps=20, decisions=4))
        self.assertFalse(keep_episode(steps=200, decisions=10))
        self.assertFalse(keep_episode(steps=20, decisions=31))
        self.assertFalse(keep_episode(steps=1, decisions=1))
        self.assertEqual(val_episode_key("val_unseen_2azQ1b91cZZ_10_3"), "val_unseen_2azQ1b91cZZ_10")

    def test_mcnemar_flags_a_significant_regression(self) -> None:
        base = [_row("s", i, 1, 10) for i in range(8)]
        new = [_row("s", i, 0, 10) for i in range(8)]
        report = should_rollback(base, new)
        self.assertTrue(report["rollback"])
        self.assertGreater(mcnemar(base, new)["base_only"], 0)

    def test_response_gap_uses_waypoint_probabilities(self) -> None:
        response = response_from_labels(
            {"clause": "continue", "waypoint": "0"},
            {"waypoint": {"0": 0.6, "stop": 0.4}, "clause": {"continue": 0.9, "done": 0.1}},
        )
        self.assertAlmostEqual(probability_gap(response), 0.2)

    def test_split_quota_balances_training_datasets(self) -> None:
        self.assertEqual(split_quota(24, (("r2r", 0.5), ("rxr", 0.5))), {"r2r": 12, "rxr": 12})
        self.assertEqual(split_quota(5, (("r2r", 0.5), ("rxr", 0.5))), {"r2r": 3, "rxr": 2})

    def test_memory_can_skip_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ep" / "memory.json"
            memory = EpisodeMemory(path, persist=False)
            memory.reset("ep", "go to the chair")
            memory.add_failure(1, 0, "collision")
            self.assertFalse(path.exists())
            self.assertEqual(memory.failure_streak, 1)

    def test_reachable_filter_keeps_unlisted_datasets(self) -> None:
        rows = [
            {"dataset": "r2r", "scene_id": "a", "episode_id": 1},
            {"dataset": "r2r", "scene_id": "a", "episode_id": 2},
            {"dataset": "rxr", "scene_id": "b", "episode_id": 1},
        ]
        kept = apply_reachable(rows, {"r2r": {("a", 1)}})
        self.assertEqual([(row["dataset"], row["episode_id"]) for row in kept], [("r2r", 1), ("rxr", 1)])

    def test_mix_keeps_equal_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = root / "dagger.jsonl"
            right = root / "original.jsonl"
            dest = root / "mixed.jsonl"
            left.write_text("\n".join(json.dumps({"id": f"d{i}"}) for i in range(3)) + "\n", encoding="utf-8")
            right.write_text("\n".join(json.dumps({"id": f"o{i}"}) for i in range(5)) + "\n", encoding="utf-8")
            self.assertEqual(mix_equal(left, right, dest), 6)
            rows = [json.loads(line) for line in dest.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(sum(row["id"].startswith("d") for row in rows), 3)
            self.assertEqual(sum(row["id"].startswith("o") for row in rows), 3)


if __name__ == "__main__":
    unittest.main()
