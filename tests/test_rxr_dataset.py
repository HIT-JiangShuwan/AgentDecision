"""RxR-CE 原文件按语言筛选，instruction 只留给 Habitat 文本字段。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentdecision.rxr_dataset import habitat_episode, instruction_language, language_tags  # noqa: E402


class RxRDatasetTest(unittest.TestCase):
    def test_language_tags(self) -> None:
        self.assertIn("en-IN", language_tags("en"))
        self.assertIsNone(language_tags("all"))

    def test_strips_timed_instruction(self) -> None:
        episode = habitat_episode(
            {
                "episode_id": "4",
                "trajectory_id": "1",
                "scene_id": "mp3d/2azQ1b91cZZ/2azQ1b91cZZ.glb",
                "start_position": [0.0, 0.0, 0.0],
                "start_rotation": [0.0, 0.0, 0.0, 1.0],
                "goals": [{"position": [1.0, 0.0, 1.0], "radius": 3.0}],
                "reference_path": [[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]],
                "instruction": {
                    "instruction_text": "Climb down the steps.",
                    "language": "en-IN",
                    "instruction_id": 72545,
                    "timed_instruction": [{"word": "Climb"}],
                },
                "info": {"role": "guide"},
            },
            scenes_dir="/data/scenes",
        )
        self.assertEqual(episode.instruction.instruction_text, "Climb down the steps.")
        self.assertFalse(hasattr(episode.instruction, "timed_instruction"))
        self.assertEqual(episode.info["language"], "en-IN")
        self.assertTrue(episode.scene_id.endswith("2azQ1b91cZZ.glb"))

    def test_instruction_language(self) -> None:
        self.assertEqual(
            instruction_language({"instruction": {"language": "hi-IN"}}),
            "hi-IN",
        )


if __name__ == "__main__":
    unittest.main()
