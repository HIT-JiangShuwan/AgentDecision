"""多卡评测把各 rank 的 progress 合成一份再算 SR/SPL。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentdecision.habitat_eval import merge_eval_output


def _write_progress(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class EvalMergeTest(unittest.TestCase):
    def test_joint_sr_spl_is_mean_over_all_ranks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_progress(
                root / "rank0" / "progress.json",
                [
                    {"scene_id": "a", "episode_id": 0, "success": 1.0, "spl": 1.0, "ne": 0.2},
                    {"scene_id": "a", "episode_id": 1, "success": 1.0, "spl": 0.8, "ne": 0.4},
                ],
            )
            _write_progress(
                root / "rank1" / "progress.json",
                [
                    {"scene_id": "b", "episode_id": 0, "success": 0.0, "spl": 0.0, "ne": 8.0},
                ],
            )
            result = merge_eval_output(root)
            self.assertEqual(result["episodes"], 3)
            self.assertAlmostEqual(result["SR"], 2.0 / 3.0)
            self.assertAlmostEqual(result["SPL"], 1.8 / 3.0)
            self.assertAlmostEqual(result["NE"], (0.2 + 0.4 + 8.0) / 3.0)
            merged = (root / "progress.json").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(merged), 3)

    def test_duplicate_episode_is_kept_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = {"scene_id": "a", "episode_id": 0, "success": 1.0, "spl": 1.0, "ne": 0.1}
            _write_progress(root / "rank0" / "progress.json", [row])
            _write_progress(root / "rank1" / "progress.json", [row])
            result = merge_eval_output(root)
            self.assertEqual(result["episodes"], 1)
            self.assertAlmostEqual(result["SR"], 1.0)


if __name__ == "__main__":
    unittest.main()
