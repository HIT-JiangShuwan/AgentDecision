"""Intern-Decision 推理加速。视觉塔保持原始 Conv3d，不改 compile_row / JPEG 合同。"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

_MODULE_NAME = "intern_decision_4b_inference"


def decision_jpeg_path(output: str | Path, pid: int | None = None, kind: str = "rgb") -> Path:
    """评测用 JPEG 落在 tmpfs，避免每步写 /data。默认前方 224，kind=pano 是 1280x640 ERP。"""

    ident = os.getpid() if pid is None else int(pid)
    name = "pano" if kind == "pano" else "rgb"
    fallback = Path(output) / f"current_{name}.jpg"
    root = Path(os.environ.get("JEV_JPEG_DIR", "/dev/shm"))
    try:
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"jev_{name}_{ident}.jpg"
        with path.open("ab"):
            pass
        return path
    except OSError:
        return fallback


def choose_attn() -> str:
    requested = (os.environ.get("JEV_ATTN") or "sdpa").strip() or "sdpa"
    if requested == "auto":
        return "flash_attention_2" if importlib.util.find_spec("flash_attn") else "sdpa"
    return requested


def configure_runtime() -> dict[str, Any]:
    flags: dict[str, Any] = {
        "tf32": False,
        "cudnn_benchmark": False,
        "cpu_threads": None,
        "attn": choose_attn(),
    }
    try:
        import torch
    except ImportError:
        return flags
    threads = int(os.environ.get("JEV_CPU_THREADS", "4"))
    try:
        torch.set_num_threads(max(1, threads))
        flags["cpu_threads"] = max(1, threads)
    except RuntimeError:
        pass
    try:
        torch.set_num_interop_threads(min(2, max(1, threads)))
    except RuntimeError:
        pass
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        flags["cudnn_benchmark"] = True
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        if os.environ.get("JEV_TF32", "0") == "1":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            flags["tf32"] = True
    return flags


def load_inference_module(checkpoint: str | Path) -> Any:
    path = Path(checkpoint) / "inference.py"
    if not path.is_file():
        raise FileNotFoundError(path)
    existing = sys.modules.get(_MODULE_NAME)
    if existing is not None and Path(getattr(existing, "__file__", "") or "") == path:
        return existing
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_decision_engine(
    checkpoint: str,
    device: str = "cuda",
    dtype: str = "bfloat16",
) -> tuple[Any, dict[str, Any]]:
    module = load_inference_module(checkpoint)
    attn = choose_attn()
    try:
        engine = module.DecisionEngine(
            checkpoint=checkpoint,
            device=device,
            dtype=dtype,
            attn_implementation=attn,
        )
    except Exception:
        if attn == "sdpa":
            raise
        attn = "sdpa"
        engine = module.DecisionEngine(
            checkpoint=checkpoint,
            device=device,
            dtype=dtype,
            attn_implementation=attn,
        )
    flags = enable_fast_inference(engine, module=module)
    flags["attn"] = attn
    return engine, flags


def warmup(engine: Any, image_path: str | None = None, rounds: int | None = None) -> None:
    """跑带图 predict，把 triton / fla / cudnn 算法选择挪到启动阶段。"""

    own = image_path is None
    path = image_path
    if own:
        from PIL import Image

        handle = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        handle.close()
        path = handle.name
        Image.new("RGB", (224, 224), (128, 128, 128)).save(path, format="JPEG", quality=90)
    request = {
        "state": {"instruction": "warmup", "step": 0},
        "questions": {
            "waypoint": {
                "type": "choice",
                "instructions": "Pick one option.",
                "criteria": {"0": "go forward", "stop": "stop here"},
            },
        },
        "images": [path],
    }
    count = 2 if rounds is None else max(1, int(rounds))
    try:
        for _ in range(count):
            engine.predict(request)
    finally:
        if own and path is not None:
            Path(path).unlink(missing_ok=True)


def enable_fast_inference(engine: Any, module: Any | None = None) -> dict[str, Any]:
    """预热并给 HF DecisionEngine 打不改权重的补丁。视觉塔保持原始 Conv3d。"""

    flags = configure_runtime()
    flags["fast_predict"] = False
    flags["compile_vision"] = False
    flags["compile_model"] = False
    if module is None:
        module = sys.modules.get(_MODULE_NAME)
    if module is not None and hasattr(engine, "backend"):
        install_fast_predict(engine, module)
        flags["fast_predict"] = True
        flags["compile_vision"] = _compile_visual(engine)
        flags["compile_model"] = _compile_model(engine)
    extra = 2 if flags["compile_vision"] or flags["compile_model"] else 0
    warmup(engine, rounds=2 + extra)
    flags["warmup"] = True
    return flags


def install_fast_predict(engine: Any, module: Any) -> None:
    """跳过 validate 里第二次 compile_row，缓存 A–Z token，H2D non_blocking，记下 encode_ms。"""

    backend = engine.backend
    tokenizer = engine.tokenizer
    symbol_ids: dict[str, int] = {}
    for symbol in getattr(module, "ANSWER_SYMBOLS", ""):
        ids = tokenizer.encode(symbol, add_special_tokens=False)
        if len(ids) == 1:
            symbol_ids[symbol] = ids[0]
    _guard_compile_row(module)
    _patch_encode(backend, module)
    _patch_score(backend)
    orig_validate = module.validate_request
    skip = module._jev_skip_compile
    import torch

    def predict(request: dict[str, Any]) -> dict[str, Any]:
        skip.on = True
        try:
            row = orig_validate(request)
        finally:
            skip.on = False
        compiled, logits, length, inference_ms = backend.score(row)
        answers = {}
        for index, field in enumerate(compiled.fields):
            question = row["questions"][field]
            options = module._options(question)
            values = [value for value, _ in options]
            encoded = []
            for symbol in compiled.symbols[field]:
                token = symbol_ids.get(symbol)
                if token is None:
                    ids = tokenizer.encode(symbol, add_special_tokens=False)
                    if len(ids) != 1:
                        raise ValueError("Candidate symbols must each encode to a single token")
                    token = ids[0]
                    symbol_ids[symbol] = token
                encoded.append(token)
            probabilities = torch.softmax(logits[index, encoded].float(), dim=-1).cpu().tolist()
            probs = dict(zip(values, probabilities))
            best = min(values, key=lambda value: (-probs[value], value))
            kind = question["type"]
            answer = {"type": kind, "probabilities": probs, "confidence": probs[best]}
            if kind == "noul":
                answer["noul"] = probs["yes"]
            elif kind == "score":
                answer["score"] = sum(float(value) * probs[value] for value in values)
                answer["legend"] = dict(options)
            else:
                answer["choice"] = best
            answers[field] = answer
        result = {
            "answers": answers,
            "usage": {"input_tokens": length, "output_tokens": len(answers)},
            "timing": {
                "inference_ms": round(inference_ms, 2),
                "encode_ms": round(float(getattr(backend, "_last_encode_ms", 0.0)), 2),
            },
        }
        result = module.scale_result(result, engine.temperature)
        for answer in result["answers"].values():
            answer["source"] = "local"
            answer["decision"] = module.argmax(answer["probabilities"])
        result["usage"]["decision_count"] = len(result["answers"])
        result["model"] = module.MODEL_NAME
        result["backend"] = engine.backend_name
        return result

    engine.predict = predict


def _guard_compile_row(module: Any) -> None:
    if getattr(module, "_jev_compile_guard", False):
        return
    original = module.compile_row
    skip = threading.local()

    def guarded(row, *args, **kwargs):
        if getattr(skip, "on", False):
            return None
        return original(row, *args, **kwargs)

    module.compile_row = guarded
    module._jev_skip_compile = skip
    module._jev_compile_guard = True
    module._jev_compile_row = original


def _patch_encode(backend: Any, module: Any) -> None:
    import copy
    from pathlib import Path as LocalPath

    from PIL import Image

    def encode(row):
        compiled = module.compile_row(row)
        if compiled is None:
            raise RuntimeError("compile_row 被跳过，encode 缺少 schema")
        messages = copy.deepcopy(compiled.messages)
        images = []
        if row.get("images"):
            converted = []
            for part in messages[1]["content"]:
                if part["type"] == "image_url":
                    path = LocalPath(part["image_url"]["url"])
                    path = path if path.is_absolute() else backend.media_root / path
                    with Image.open(path) as image:
                        images.append(image.convert("RGB"))
                    converted.append({"type": "image"})
                else:
                    converted.append(part)
            messages[1]["content"] = converted
        template = backend.processor if images else backend.tokenizer
        text = template.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
            add_vision_id=True,
        )
        if images:
            batch = backend.processor(text=[text], images=images, return_tensors="pt", padding=False)
        else:
            batch = backend.tokenizer(text, add_special_tokens=False, return_tensors="pt")
        length = batch["input_ids"].shape[-1]
        if length > backend.max_length:
            raise ValueError(f"Example has {length} tokens, above {backend.max_length}; truncation is forbidden")
        positions = (batch["input_ids"][0] == backend.marker_id).nonzero().flatten() - 1
        if len(positions) != len(compiled.fields) or (positions < 0).any():
            raise ValueError("Decision marker count or position mismatch")
        return compiled, batch, positions

    backend.encode = encode


def _patch_score(backend: Any) -> None:
    import torch

    @torch.inference_mode()
    def score(row):
        started = time.perf_counter()
        compiled, batch, positions = backend.encode(row)
        backend._last_encode_ms = (time.perf_counter() - started) * 1000
        if backend.device.type == "cuda":
            torch.cuda.synchronize(backend.device)
            if hasattr(batch, "pin_memory"):
                try:
                    batch = batch.pin_memory()
                except Exception:
                    pass
        started = time.perf_counter()
        batch = batch.to(backend.device, non_blocking=backend.device.type == "cuda")
        positions = positions.to(backend.device, non_blocking=backend.device.type == "cuda")
        output = backend.model(**batch, use_cache=False, logits_to_keep=positions).logits[0]
        if backend.device.type == "cuda":
            torch.cuda.synchronize(backend.device)
        return compiled, output, batch["input_ids"].shape[-1], (time.perf_counter() - started) * 1000

    backend.score = score


def _compile_visual(engine: Any) -> bool:
    if os.environ.get("JEV_COMPILE_VISION", "0") != "1":
        return False
    try:
        import torch
    except ImportError:
        return False
    model = engine.backend.model
    parent, name, visual = _visual_module(model)
    if visual is None or parent is None or name is None:
        return False
    setattr(parent, name, torch.compile(visual, dynamic=False))
    return True


def _compile_model(engine: Any) -> bool:
    if os.environ.get("JEV_COMPILE", "0") != "1":
        return False
    try:
        import torch
    except ImportError:
        return False
    engine.backend.model = torch.compile(engine.backend.model, dynamic=True)
    return True


def _visual_module(model: Any) -> tuple[Any, str, Any] | tuple[None, None, None]:
    visual = getattr(model, "visual", None)
    if visual is not None:
        return model, "visual", visual
    inner = getattr(model, "model", None)
    visual = getattr(inner, "visual", None) if inner is not None else None
    if visual is not None:
        return inner, "visual", visual
    return None, None, None


def flags_line(flags: dict[str, Any]) -> str:
    return "jev_speed " + json.dumps(flags, ensure_ascii=False)
