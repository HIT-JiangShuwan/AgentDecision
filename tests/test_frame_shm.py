"""决策图经过共享内存后和原图一致。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipUnless(np is not None, "需要 numpy")
class FrameShmTest(unittest.TestCase):
    def test_roundtrip(self) -> None:
        from agentdecision.frame_shm import FrameBuffer, load_frame

        image = np.arange(12 * 8 * 3, dtype=np.uint8).reshape(12, 8, 3)
        buffer = FrameBuffer()
        try:
            spec = buffer.write(image)
            self.assertEqual(spec["shape"], [12, 8, 3])
            self.assertTrue(np.array_equal(load_frame(spec), image))
        finally:
            buffer.close()

    def test_worker_frame_files_are_isolated_and_cleaned(self) -> None:
        import agentdecision.frame_shm as frames
        from PIL import Image

        image = np.full((2, 3, 3), 127, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(frames, '_FRAME_DIR', Path(temp)), \
             patch.object(frames, '_FRAME_PATH', None), \
             patch.object(frames, '_FRAME_PID', None), \
             patch.object(frames, 'load_frame', return_value=image), \
             patch.object(frames.os, 'getpid', return_value=101) as getpid:
            first = Path(frames.attach_image({'image_shm': {'name': 'first'}})['images'][0])
            self.assertTrue(np.array_equal(np.asarray(Image.open(first)), image))
            self.assertEqual(first, Path(frames.attach_image({'image_shm': {'name': 'first'}})['images'][0]))
            getpid.return_value = 102
            second = Path(frames.attach_image({'image_shm': {'name': 'second'}})['images'][0])
            self.assertNotEqual(first, second)
            self.assertTrue(first.exists())
            frames._cleanup_frame()
            self.assertFalse(second.exists())
            self.assertTrue(first.exists())


if __name__ == "__main__":
    unittest.main()
