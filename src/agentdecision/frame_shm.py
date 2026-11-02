"""评测进程和推理进程之间传一帧 RGB，不经过 JPEG。"""

from __future__ import annotations

import atexit
import os
import tempfile
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any

import numpy as np

_MAX_BYTES = 256 * 256 * 3
_FRAME_DIR = Path("/dev/shm")
_FRAME_PATH: Path | None = None
_FRAME_PID: int | None = None


def _frame_path() -> Path:
    global _FRAME_PATH, _FRAME_PID
    pid = os.getpid()
    if _FRAME_PATH is None or _FRAME_PID != pid:
        fd, path = tempfile.mkstemp(prefix="jev_frame_", suffix=".bmp", dir=_FRAME_DIR)
        os.close(fd)
        _FRAME_PATH = Path(path)
        _FRAME_PID = pid
    return _FRAME_PATH


def _cleanup_frame() -> None:
    if _FRAME_PATH is not None and _FRAME_PID == os.getpid():
        try:
            _FRAME_PATH.unlink(missing_ok=True)
        except OSError:
            pass


atexit.register(_cleanup_frame)


class FrameBuffer:
    """一块固定大小的共享内存。写入后把名字和形状放进请求。"""

    def __init__(self) -> None:
        self._shm = shared_memory.SharedMemory(create=True, size=_MAX_BYTES)
        self.name = self._shm.name

    def write(self, image: np.ndarray) -> dict[str, Any]:
        packed = np.ascontiguousarray(image, dtype=np.uint8)
        if packed.ndim != 3 or packed.shape[2] != 3:
            raise ValueError(f"决策图应为 HWC RGB，收到 {packed.shape}")
        if packed.size > _MAX_BYTES:
            raise ValueError(f"决策图 {packed.shape} 超过共享内存 {_MAX_BYTES} 字节")
        flat = np.ndarray((_MAX_BYTES,), dtype=np.uint8, buffer=self._shm.buf)
        flat[: packed.size] = packed.reshape(-1)
        return {"name": self.name, "shape": [int(v) for v in packed.shape], "dtype": "uint8"}

    def close(self) -> None:
        self._shm.close()
        try:
            self._shm.unlink()
        except FileNotFoundError:
            pass


def load_frame(spec: dict[str, Any]) -> np.ndarray:
    shape = tuple(int(v) for v in spec["shape"])
    if spec.get("dtype", "uint8") != "uint8" or len(shape) != 3 or shape[2] != 3:
        raise ValueError(f"无法读取决策图: {spec}")
    count = int(np.prod(shape))
    if count > _MAX_BYTES:
        raise ValueError(f"决策图过大: {shape}")
    shm = shared_memory.SharedMemory(name=str(spec["name"]))
    try:
        flat = np.ndarray((_MAX_BYTES,), dtype=np.uint8, buffer=shm.buf)
        return flat[:count].reshape(shape).copy()
    finally:
        shm.close()


def attach_image(request: dict[str, Any]) -> dict[str, Any]:
    """把 image_shm 写成推理进程能读的 BMP，请求里只留 images 路径。"""

    spec = request.get("image_shm")
    if not spec:
        return request
    from PIL import Image

    path = _frame_path()
    Image.fromarray(load_frame(spec), mode="RGB").save(path, format="BMP")
    prepared = dict(request)
    prepared.pop("image_shm", None)
    prepared["images"] = [str(path)]
    return prepared
