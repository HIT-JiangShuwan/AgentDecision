"""在 Intern-Decision 的解释器里加载 4B，并从 stdin 接收选点请求。"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path


def main() -> None:
    _ensure_src()
    checkpoint = os.environ.get("INTERN_DECISION_CHECKPOINT", "/data/yinxin/models/Intern-Decision-4B")
    response = _response_stream()
    try:
        from agentdecision.jev_speed import flags_line, load_decision_engine

        engine, flags = load_decision_engine(
            checkpoint,
            device=os.environ.get("AGENT_DECISION_DEVICE", "cuda"),
            dtype=os.environ.get("AGENT_DECISION_DTYPE", "bfloat16"),
        )
        print(flags_line(flags), flush=True)
    except Exception:
        response.write(json.dumps({"ready": False, "error": traceback.format_exc()}) + "\n")
        response.flush()
        raise
    response.write(json.dumps({"ready": True, "model": "Intern-Decision-4B", "speed": flags}) + "\n")
    response.flush()
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        message = json.loads(text)
        if message.get("cmd") == "close":
            break
        try:
            prepared = _with_image(message["request"])
            prediction = engine.predict(prepared)
            payload = {
                "id": message.get("id"),
                "ok": True,
                "response": prediction,
            }
        except Exception as exc:
            payload = {
                "id": message.get("id"),
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        response.write(json.dumps(payload) + "\n")
        response.flush()


def _with_image(request: dict) -> dict:
    from agentdecision.frame_shm import attach_image

    return attach_image(request)


def _ensure_src() -> None:
    src = Path(__file__).resolve().parents[1] / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def _response_stream():
    fd = os.environ.get("JEV_RESPONSE_FD")
    if not fd:
        return sys.stdout
    return os.fdopen(int(fd), "w", buffering=1)


if __name__ == "__main__":
    main()
