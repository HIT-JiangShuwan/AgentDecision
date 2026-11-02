"""视觉塔保持原始 Conv3d；推理加速不改 prompt 合同。"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class VisionSpeedTest(unittest.TestCase):
    def test_linear_patch_is_gone(self) -> None:
        import agentdecision.jev_speed as speed

        self.assertFalse(hasattr(speed, "patch_vision_embed"))
        self.assertFalse(hasattr(speed, "restore_vision_embed"))

    def test_warmup_calls_predict_twice(self) -> None:
        from agentdecision.jev_speed import enable_fast_inference

        class _Engine:
            def __init__(self) -> None:
                self.calls = 0

            def predict(self, _request: dict) -> dict:
                self.calls += 1
                return {}

        engine = _Engine()
        flags = enable_fast_inference(engine)
        self.assertTrue(flags["warmup"])
        self.assertFalse(flags["fast_predict"])
        self.assertEqual(engine.calls, 2)

    def test_jpeg_prefers_tmpfs(self) -> None:
        from agentdecision.jev_speed import decision_jpeg_path

        with tempfile.TemporaryDirectory() as tmp:
            path = decision_jpeg_path(tmp, pid=123456)
            if Path("/dev/shm").exists() and os.access("/dev/shm", os.W_OK):
                self.assertEqual(path, Path("/dev/shm") / "jev_rgb_123456.jpg")
                path.unlink(missing_ok=True)
            else:
                self.assertEqual(path, Path(tmp) / "current_rgb.jpg")

    def test_pano_jpeg_uses_distinct_name(self) -> None:
        from agentdecision.jev_speed import decision_jpeg_path

        with tempfile.TemporaryDirectory() as tmp:
            path = decision_jpeg_path(tmp, pid=7, kind="pano")
            if Path("/dev/shm").exists() and os.access("/dev/shm", os.W_OK):
                self.assertEqual(path, Path("/dev/shm") / "jev_pano_7.jpg")
                path.unlink(missing_ok=True)
            else:
                self.assertEqual(path, Path(tmp) / "current_pano.jpg")

    def test_jpeg_falls_back_when_tmpfs_unwritable(self) -> None:
        from agentdecision.jev_speed import decision_jpeg_path

        with tempfile.TemporaryDirectory() as tmp:
            previous = os.environ.get("JEV_JPEG_DIR")
            blocked = Path(tmp) / "not_a_dir"
            blocked.write_text("x", encoding="utf-8")
            os.environ["JEV_JPEG_DIR"] = str(blocked)
            try:
                path = decision_jpeg_path(tmp, pid=1)
                self.assertEqual(path, Path(tmp) / "current_rgb.jpg")
            finally:
                if previous is None:
                    os.environ.pop("JEV_JPEG_DIR", None)
                else:
                    os.environ["JEV_JPEG_DIR"] = previous

    def test_choose_attn_defaults_to_sdpa(self) -> None:
        from agentdecision.jev_speed import choose_attn

        previous = os.environ.get("JEV_ATTN")
        os.environ.pop("JEV_ATTN", None)
        try:
            self.assertEqual(choose_attn(), "sdpa")
        finally:
            if previous is None:
                os.environ.pop("JEV_ATTN", None)
            else:
                os.environ["JEV_ATTN"] = previous


if __name__ == "__main__":
    unittest.main()
