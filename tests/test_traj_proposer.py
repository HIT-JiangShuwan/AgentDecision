"""曲率轨迹提案：几何、训练池隔离，以及可选的网络冒烟。"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentdecision.traj_data import (
    examples_from_gt,
    local_horizon,
    read_jsonl,
    training_pool_rejection,
    write_synthetic,
)
from agentdecision.traj_lattice import (
    body_roundtrip,
    build_anchors,
    clearance_along,
    oracle_anchor,
    propose_lattice,
    resample_polyline,
    sample_arc,
)
from agentdecision.traj_map import depth_to_ego_map, render_box_depth
from agentdecision.traj_schema import DEFAULT_K, TrajectoryCandidate


class LatticeGeometryTest(unittest.TestCase):
    def test_straight_and_left_arc(self) -> None:
        pts, yaws = sample_arc(0.0, 1.0)
        self.assertEqual(pts[0], (0.0, 0.0))
        self.assertAlmostEqual(pts[-1][0], 1.0)
        self.assertAlmostEqual(pts[-1][1], 0.0)
        self.assertTrue(all(abs(yaw) < 1e-8 for yaw in yaws))
        left, _yaw = sample_arc(0.5, 1.0)
        self.assertGreater(left[-1][1], 0.2)
        self.assertLess(left[-1][0], 1.0)

    def test_body_roundtrip(self) -> None:
        forward_m, left_m = body_roundtrip((1.0, 2.0, 3.0), (0.0, 0.0, -1.0), 1.5, -0.25)
        self.assertAlmostEqual(forward_m, 1.5, places=6)
        self.assertAlmostEqual(left_m, -0.25, places=6)

    def test_local_horizon_follows_expert(self) -> None:
        locations = [[0.0, 0.0, -index * 0.25] for index in range(12)]
        local = local_horizon(locations, 0.0, horizon_m=1.0, ds=0.25)
        self.assertIsNotNone(local)
        pts, _yaw = local
        self.assertEqual(pts[0], (0.0, 0.0))
        self.assertAlmostEqual(pts[-1][0], 1.0, places=5)
        self.assertAlmostEqual(pts[-1][1], 0.0, places=5)

    def test_oracle_picks_matching_anchor(self) -> None:
        anchors = build_anchors()
        chosen = anchors[7]
        index, cost = oracle_anchor(chosen.pts, anchors)
        self.assertEqual(index, chosen.index)
        self.assertLess(cost, 1e-6)

    def test_resample_endpoints(self) -> None:
        pts = ((0.0, 0.0), (0.5, 0.0), (1.0, 0.2))
        sampled = resample_polyline(pts, 5)
        self.assertEqual(len(sampled), 5)
        self.assertAlmostEqual(sampled[0][0], 0.0)
        self.assertAlmostEqual(sampled[-1][0], 1.0)
        self.assertAlmostEqual(sampled[-1][1], 0.2)

    def test_lattice_topk_and_missing_depth(self) -> None:
        anchors = build_anchors()
        proposed = propose_lattice(anchors, None, DEFAULT_K)
        self.assertEqual(len(proposed), DEFAULT_K)
        self.assertTrue(all(math.isinf(item.clearance_min) for item in proposed))
        self.assertEqual([item.id for item in proposed], list(range(DEFAULT_K)))

    def test_depth_wall_blocks_straight_anchor(self) -> None:
        depth = render_box_depth(
            [(0.95, 1.05, -0.35, 0.35, 0.3, 1.6)],
            height=64,
            width=128,
        )
        ego = depth_to_ego_map(depth, stride=1)
        self.assertIsNotNone(ego)
        self.assertGreater(float(ego.occupancy.sum()), 0.0)
        proposed = propose_lattice(build_anchors(), ego, DEFAULT_K)
        self.assertGreater(len(proposed), 0)
        self.assertTrue(all(not (abs(item.kappa) < 1e-6 and item.length >= 0.9) for item in proposed))
        straight = next(anchor for anchor in build_anchors() if abs(anchor.kappa) < 1e-6 and anchor.length >= 1.0)
        self.assertLess(clearance_along(ego, straight.pts), 0.10)

    def test_schema_roundtrip_infinite_clearance(self) -> None:
        pts, yaw = sample_arc(0.0, 0.75)
        raw = TrajectoryCandidate(0, pts, yaw, 0.0, 0.0, 0.75, math.inf, 0.2, 3).to_dict()
        self.assertIsNone(raw["clearance_min"])
        restored = TrajectoryCandidate.from_dict(raw)
        self.assertTrue(math.isinf(restored.clearance_min))
        self.assertEqual(restored.T, len(pts))


class TrainPoolTest(unittest.TestCase):
    def test_rejects_unseen_and_val_scenes(self) -> None:
        self.assertIsNone(training_pool_rejection("train", "train/000-abc/abc.glb"))
        self.assertIsNone(training_pool_rejection("train", "mp3d/1pXnuDYAj8r/1pXnuDYAj8r.glb"))
        self.assertIsNotNone(training_pool_rejection("val_unseen", "train/abc"))
        self.assertIsNotNone(training_pool_rejection("train", "val/00800-foo/foo.glb"))
        self.assertIsNotNone(training_pool_rejection("train", "mp3d/val_unseen/foo.glb"))

    def test_gt_export_drops_val_and_instruction(self) -> None:
        path = [[0.0, 0.0, -index * 0.5] for index in range(8)]
        payload = {
            "episodes": [
                {
                    "episode_id": 1,
                    "scene_id": "train/a/a.glb",
                    "reference_path": path,
                    "instruction": {"instruction_text": "walk past the table"},
                },
                {
                    "episode_id": 2,
                    "scene_id": "val/b/b.glb",
                    "reference_path": path,
                    "instruction": {"instruction_text": "do not use me"},
                },
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            gt = Path(tmp) / "train.json"
            gt.write_text(json.dumps(payload), encoding="utf-8")
            examples, stats = examples_from_gt(gt, dataset="panovln", split="train", limit_episodes=10)
        self.assertEqual(stats["episodes_rejected"], 1)
        self.assertEqual(stats["episodes_used"], 1)
        self.assertTrue(examples)
        self.assertTrue(all(example.scene_id.startswith("train/") for example in examples))
        self.assertFalse(any(hasattr(example, "instruction") for example in examples))

    def test_synthetic_jsonl_has_no_instruction_and_rejects_unseen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jsonl = write_synthetic(root, limit=8, seed=1, scenes=4, holdout_scenes=1)
            text = jsonl.read_text(encoding="utf-8")
            self.assertNotIn("instruction", text)
            examples = read_jsonl(jsonl)
            self.assertEqual(len(examples), 8)
            self.assertTrue(any(example.holdout for example in examples))
            self.assertTrue(any(example.rgb is not None for example in examples))
            bad = root / "bad.jsonl"
            bad.write_text(json.dumps({
                "id": "x",
                "dataset": "r2r",
                "split": "val_unseen",
                "scene_id": "train/a",
                "episode_id": "1",
                "step": 0,
                "rgb": None,
                "depth": None,
                "gt_pts": [[0.0, 0.0], [1.0, 0.0]],
                "gt_yaw": [0.0, 0.0],
                "holdout": False,
                "instruction": "turn left",
            }) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_jsonl(bad)

    def test_geometry_modules_import_without_torch(self) -> None:
        script = (
            "import builtins\n"
            "real = builtins.__import__\n"
            "def block(name, globals=None, locals=None, fromlist=(), level=0):\n"
            "    if name == 'torch' or name.startswith('torch.'):\n"
            "        raise ImportError('blocked')\n"
            "    return real(name, globals, locals, fromlist, level)\n"
            "builtins.__import__ = block\n"
            "import agentdecision.traj_train\n"
            "import agentdecision.traj_eval_geo\n"
            "import agentdecision.traj_lattice\n"
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src")
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


class NetSmokeTest(unittest.TestCase):
    def test_forward_and_overfit_probe(self) -> None:
        try:
            import torch
            from agentdecision.traj_net import TrajProposerNet, proposer_loss, stack_observation
        except ImportError:
            self.skipTest("torch 不可用")
        import inspect

        import numpy as np

        torch.manual_seed(0)
        signature = inspect.signature(TrajProposerNet.forward)
        self.assertEqual(list(signature.parameters), ["self", "rgb", "bev"])
        anchors = build_anchors()
        model = TrajProposerNet(len(anchors))
        images = []
        bevs = []
        oracles = []
        targets = []
        for anchor in anchors:
            canvas = np.zeros((64, 128, 3), dtype=np.float32)
            column = anchor.index % 7
            row = anchor.index // 7
            canvas[row * 20 + 2 : row * 20 + 16, column * 18 + 2 : column * 18 + 16] = (1.0, 0.8, 0.1)
            images.append(stack_observation(canvas, None))
            bevs.append(torch.zeros(1, 32, 32))
            oracles.append(anchor.index)
            targets.append(torch.zeros(2))
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
        before = model.score.weight.detach().clone()
        model.train()
        last = None
        for _ in range(40):
            optimizer.zero_grad(set_to_none=True)
            logits, residual = model(torch.stack(images), torch.stack(bevs))
            loss, _parts = proposer_loss(
                logits,
                residual,
                torch.tensor(oracles),
                torch.stack(targets),
                torch.zeros(len(anchors), len(anchors)),
            )
            loss.backward()
            optimizer.step()
            last = float(loss.detach())
        self.assertLess(last, 1.0)
        self.assertFalse(torch.equal(before, model.score.weight.detach()))
        model.eval()
        with torch.no_grad():
            logits, _residual = model(torch.stack(images), torch.stack(bevs))
        picked = logits.argmax(dim=-1).tolist()
        accuracy = sum(int(pred == gold) for pred, gold in zip(picked, oracles)) / len(oracles)
        self.assertGreaterEqual(accuracy, 0.8)


if __name__ == "__main__":
    unittest.main()
