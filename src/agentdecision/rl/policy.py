"""选择字段的联合对数概率。温度只用于采样，old_logprob 不除温度。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_

from .loss import dapo_loss


def request_fingerprint(row: dict[str, Any]) -> str | None:
    if row.get("image_shm"):
        return None
    images = row.get("images", [])
    if not isinstance(images, list):
        return None
    hashes = []
    for image in images:
        if not isinstance(image, str) or not Path(image).is_absolute():
            return None
        try:
            digest = hashlib.sha256(Path(image).read_bytes()).hexdigest()
        except OSError:
            return None
        hashes.append(digest)
    normalized = dict(row)
    if "images" in normalized:
        normalized["images"] = hashes
    try:
        return json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return None


def _entropy(option_logits: torch.Tensor) -> float:
    log_probs = torch.log_softmax(option_logits.float(), dim=-1)
    probs = log_probs.exp()
    return float(-(probs * log_probs).sum())


def _load_inference(checkpoint: str):
    root = Path(checkpoint)
    path = root / "inference.py"
    if not path.is_file():
        path = Path("/data/yinxin/models/Intern-Decision-4B/inference.py")
    spec = importlib.util.spec_from_file_location("intern_decision_policy_inference", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class DecisionPolicy:
    def __init__(self, checkpoint: str, *, lr: float = 2e-7, device: str = "cuda", trainable: bool = True) -> None:
        module = _load_inference(checkpoint)
        self.checkpoint = checkpoint
        self.device = torch.device(device)
        self.backend = module.HFBackend(checkpoint, device=device, dtype="bfloat16")
        self.tokenizer = self.backend.tokenizer
        self.model = self.backend.model
        self.model.eval()
        self.model.config.use_cache = False
        frozen = 0
        for name, param in self.model.named_parameters():
            if any(part in name for part in ("visual", "vision_tower", "merger")):
                param.requires_grad = False
                frozen += 1
        if trainable and not any(param.requires_grad for param in self.model.parameters()):
            raise RuntimeError("没有可训练参数")
        if frozen == 0:
            raise RuntimeError("没有冻结视觉参数")
        self._master: dict[str, torch.nn.Parameter] = {}
        if trainable:
            shared: dict[int, torch.nn.Parameter] = {}
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                key = param.data_ptr()
                if key not in shared:
                    shared[key] = torch.nn.Parameter(param.detach().to(dtype=torch.float32, device="cpu").clone())
                self._master[name] = shared[key]
            self.optimizer = torch.optim.AdamW(self._unique_master(), lr=lr, weight_decay=0.01, foreach=False)
        else:
            self.optimizer = None
        self.version = 0
        self.reuse_anchor = os.environ.get("RL_REUSE_ANCHOR", "1") == "1"

    def prepare(self, row: dict[str, Any]):
        """模板、图像和选项符号都在 CPU 上编完。GPU 前向不再碰 tokenizer。"""

        compiled, batch, positions = self.backend.encode(row)
        option_ids = tuple(self._symbol_ids(compiled.symbols[field]) for field in compiled.fields)
        return compiled, batch, positions, option_ids

    def score(
        self,
        prepared,
        row: dict[str, Any],
        *,
        temperature: float = 0.0,
        cache: dict[str, Any] | None = None,
        cache_key: str | None = None,
    ) -> tuple[dict[str, str], float, dict[str, dict[str, float]], float]:
        if cache is not None and cache_key is not None and cache_key in cache:
            compiled, logits, option_ids = cache[cache_key]
        else:
            compiled, logits = self._logits_from(prepared, grad=False)
            option_ids = prepared[3]
            if cache is not None and cache_key is not None:
                cache[cache_key] = (compiled, logits, option_ids)
        labels, logprob, probabilities, entropy = self._draw(row, compiled, logits, option_ids, temperature)
        return labels, float(logprob), probabilities, entropy

    def sample(self, row: dict[str, Any], *, temperature: float = 0.0) -> tuple[dict[str, str], float, dict[str, dict[str, float]], float]:
        return self.score(self.prepare(row), row, temperature=temperature)

    def score_batch(self, jobs: list[tuple[dict[str, Any], float, dict[str, Any] | None, str | None]]) -> list[Any]:
        prepared = []
        misses = []
        cached: dict[int, tuple[Any, Any, Any]] = {}
        for index, (row, _temperature, cache, key) in enumerate(jobs):
            if cache is not None and key is not None and key in cache:
                cached[index] = cache[key]
            else:
                misses.append(index)
                prepared.append(self.prepare(row))
        logits = self._logits_batch(prepared)
        for index, item, (compiled, output) in zip(misses, prepared, logits):
            cache, key = jobs[index][2:]
            value = (compiled, output, item[3])
            cached[index] = value
            if cache is not None and key is not None:
                cache[key] = value
        results = []
        for index, (row, temperature, _cache, _key) in enumerate(jobs):
            compiled, output, option_ids = cached[index]
            labels, logprob, probabilities, entropy = self._draw(row, compiled, output, option_ids, temperature)
            results.append((labels, float(logprob), probabilities, entropy))
        return results

    def _logits_batch(self, prepared: list[Any]) -> list[tuple[Any, torch.Tensor]]:
        if not prepared:
            return []
        if len(prepared) == 1:
            return [self._logits_from(prepared[0], grad=False)]
        batches = [item[1] for item in prepared]
        sequence_keys = {'input_ids', 'attention_mask', 'mm_token_type_ids'}
        visual_keys = {'pixel_values', 'image_grid_thw'}
        keys = set().union(*(batch.keys() for batch in batches))
        if not keys <= sequence_keys | visual_keys:
            raise ValueError(f'策略微批不支持的输入字段: {sorted(keys - sequence_keys - visual_keys)}')
        if any(('pixel_values' in batch) != ('image_grid_thw' in batch) for batch in batches):
            raise ValueError('策略微批的图像数据与网格不匹配')
        keys.add('attention_mask')
        lengths = [int(batch['input_ids'].shape[1]) for batch in batches]
        max_length = max(lengths)
        merged: dict[str, torch.Tensor] = {}
        for key in sequence_keys & keys:
            rows = []
            for batch, length in zip(batches, lengths):
                value = batch.get(key)
                if value is None:
                    if key == 'attention_mask':
                        value = torch.ones_like(batch['input_ids'])
                    elif key == 'mm_token_type_ids':
                        value = torch.zeros_like(batch['input_ids'])
                    else:
                        raise ValueError(f'策略微批缺少 {key}')
                fill = int(self.tokenizer.pad_token_id or 0) if key == 'input_ids' else 0
                rows.append(torch.nn.functional.pad(value, (0, max_length - length), value=fill))
            merged[key] = torch.cat(rows, dim=0).to(self.device)
        for key in visual_keys & keys:
            merged[key] = torch.cat([batch[key] for batch in batches if key in batch], dim=0).to(self.device)
        positions = sorted({int(position) for item in prepared for position in item[2].tolist()})
        index_by_position = {position: index for index, position in enumerate(positions)}
        position_tensor = torch.tensor(positions, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            output = self.model(**merged, use_cache=False, logits_to_keep=position_tensor).logits
        return [(item[0], output[index, [index_by_position[int(pos)] for pos in item[2].tolist()]].clone())
                for index, item in enumerate(prepared)]

    def update(self, examples: list[dict[str, Any]], *, epochs: int = 2,
               max_approx_kl: float = 0.2, max_clip_fraction: float = 0.5) -> dict[str, float]:
        if self.optimizer is None:
            raise RuntimeError("采样副本不能更新")
        if not examples:
            raise ValueError("没有可训练的决策")
        if epochs < 1:
            raise ValueError("epochs 至少为 1")
        loss = 0.0
        grad_norm = 0.0
        master_delta = 0.0
        bf16_delta = 0.0
        per_epoch: dict[str, float] = {}
        for epoch in range(1, epochs + 1):
            self.optimizer.zero_grad(set_to_none=True)
            self.model.zero_grad(set_to_none=True)
            loss = self._loss(examples)
            self._copy_grads_to_master()
            grad_norm = float(clip_grad_norm_(self._unique_master(), 1.0))
            self.optimizer.step()
            master_delta, bf16_delta = self._copy_master_to_model()
            self.version += 1
            kl, clip_frac = self._epoch_stats(examples)
            if not math.isfinite(kl) or kl > max_approx_kl or clip_frac > max_clip_fraction:
                raise RuntimeError(
                    f'策略更新漂移过大，停止训练且不保存本轮: '
                    f'approx_kl={kl:.6g}, clip_fraction={clip_frac:.6g}'
                )
            per_epoch[f"loss_epoch{epoch}"] = loss
            per_epoch[f"approx_kl_epoch{epoch}"] = kl
            per_epoch[f"clip_frac_epoch{epoch}"] = clip_frac
        return {
            "loss": loss,
            "version": float(self.version),
            "grad_norm": grad_norm,
            "master_delta_l2": master_delta,
            "bf16_delta_l2": bf16_delta,
            "approx_kl": per_epoch[f"approx_kl_epoch{epochs}"],
            "lr": float(self.optimizer.param_groups[0]["lr"]),
            "loss_forwards": self._last_loss_forward_calls,
            "stats_forwards": self._last_stats_forward_calls,
            **per_epoch,
        }

    def save(self, dest: Path) -> None:
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(dest)
        self.tokenizer.save_pretrained(dest)
        source = Path(self.checkpoint)
        for name in (
            "inference.py",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
            "chat_template.jinja",
            "generation_config.json",
        ):
            src = source / name
            if src.is_file() and not (dest / name).exists():
                shutil.copy2(src, dest / name)

    def _epoch_stats(self, examples: list[dict[str, Any]], *, sample_size: int = 32) -> tuple[float, float]:
        """这一步之后的近似 KL，以及 ratio 落在 [0.8, 1.28] 外的比例。"""

        chosen = examples if len(examples) <= sample_size else random.sample(examples, sample_size)
        kls = []
        clipped = 0
        cache: dict[str, Any] = {}
        forwards = 0
        with torch.no_grad():
            for example in chosen:
                key = request_fingerprint(example["request"]) if getattr(self, "reuse_anchor", True) else None
                if key is not None and key in cache:
                    compiled, logits, option_ids = cache[key]
                else:
                    prepared = self.prepare(example["request"])
                    compiled, logits = self._logits_from(prepared, grad=False)
                    option_ids = prepared[3]
                    forwards += 1
                    if key is not None:
                        cache[key] = (compiled, logits, option_ids)
                new = float(self._logprob(example["request"], compiled, logits, option_ids, example["label"]))
                old = float(example["old_logprob"])
                kls.append(old - new)
                ratio = math.exp(new - old)
                if ratio < 0.8 or ratio > 1.28:
                    clipped += 1
        self._last_stats_forward_calls = forwards
        return sum(kls) / len(kls), clipped / len(kls)

    def _unique_master(self) -> list[torch.nn.Parameter]:
        unique: list[torch.nn.Parameter] = []
        seen: set[int] = set()
        for tensor in self._master.values():
            if id(tensor) in seen:
                continue
            seen.add(id(tensor))
            unique.append(tensor)
        return unique

    def _copy_grads_to_master(self) -> None:
        copied: set[int] = set()
        for name, param in self.model.named_parameters():
            master = self._master.get(name)
            if master is None:
                continue
            if id(master) in copied:
                param.grad = None
                continue
            copied.add(id(master))
            if param.grad is None:
                master.grad = None
            else:
                master.grad = param.grad.detach().to(dtype=torch.float32, device=master.device)
            param.grad = None

    def _copy_master_to_model(self) -> tuple[float, float]:
        master_sq = 0.0
        bf16_sq = 0.0
        copied: set[int] = set()
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                master = self._master.get(name)
                if master is None or id(master) in copied:
                    continue
                copied.add(id(master))
                reference = param.data.detach().to(dtype=torch.float32, device=master.device)
                master_sq += float((master.data - reference).pow(2).sum())
                updated = master.data.detach().to(dtype=param.dtype, device=param.device)
                bf16_sq += float((updated - param.data.detach()).float().pow(2).sum())
                param.data.copy_(updated)
        return math.sqrt(master_sq), math.sqrt(bf16_sq)

    def _loss(self, examples: list[dict[str, Any]]) -> float:
        """相同输入共享一次前向，按原始样本数求均值后逐组反传。"""

        count = len(examples)
        total = 0.0
        grouped: dict[Any, list[dict[str, Any]]] = {}
        for index, example in enumerate(examples):
            key = request_fingerprint(example["request"]) if getattr(self, "reuse_anchor", True) else None
            grouped.setdefault(("request", key) if key is not None else ("sample", index), []).append(example)
        self._last_loss_forward_calls = len(grouped)
        for group in grouped.values():
            prepared = self.prepare(group[0]["request"])
            compiled, logits = self._logits_from(prepared, grad=True)
            losses = []
            for example in group:
                new = self._logprob(example["request"], compiled, logits, prepared[3], example["label"])
                old = torch.tensor(float(example["old_logprob"]), device=new.device)
                advantage = torch.tensor(float(example["advantage"]), device=new.device)
                loss_i, _ratio = dapo_loss(new, old, advantage)
                losses.append(loss_i)
            group_loss = torch.stack(losses).sum()
            total += float(group_loss.detach())
            (group_loss / count).backward()
            del compiled, logits, losses, group_loss, loss_i, new
        return total / count

    def _logits_from(self, prepared, *, grad: bool):
        compiled, batch, positions = prepared[:3]
        batch = {
            key: value.to(self.device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        positions = positions.to(self.device)
        if grad:
            output = self.model(**batch, use_cache=False, logits_to_keep=positions)
        else:
            with torch.inference_mode():
                output = self.model(**batch, use_cache=False, logits_to_keep=positions)
        return compiled, output.logits[0]

    def _draw(self, row, compiled, logits, option_ids, temperature: float):
        labels: dict[str, str] = {}
        probabilities: dict[str, dict[str, float]] = {}
        logprob = torch.zeros((), device=logits.device)
        entropy = 0.0
        for index, field in enumerate(compiled.fields):
            values, option_logits = self._options(row, compiled, logits, str(field), index, option_ids[index])
            if temperature == 0.0:
                pick = int(torch.argmax(option_logits).item())
            else:
                probs = torch.softmax(option_logits.float() / temperature, dim=-1)
                pick = int(torch.multinomial(probs, 1).item())
            chosen = torch.log_softmax(option_logits.float(), dim=-1)
            logprob = logprob + chosen[pick]
            entropy += _entropy(option_logits)
            labels[str(field)] = values[pick]
            probabilities[str(field)] = {value: float(prob) for value, prob in zip(values, torch.softmax(option_logits.float(), dim=-1))}
        return labels, logprob, probabilities, entropy

    def _logprob(self, row, compiled, logits, option_ids, label: dict[str, str]) -> torch.Tensor:
        total = torch.zeros((), device=logits.device)
        for index, field in enumerate(compiled.fields):
            name = str(field)
            values, option_logits = self._options(row, compiled, logits, name, index, option_ids[index])
            if label[name] not in values:
                raise ValueError(f"{name} 的标签 {label[name]} 不在选项里")
            chosen = torch.log_softmax(option_logits.float(), dim=-1)
            total = total + chosen[values.index(label[name])]
        return total

    def _symbol_ids(self, symbols) -> tuple[int, ...]:
        ids = []
        for symbol in symbols:
            encoded = self.tokenizer.encode(symbol, add_special_tokens=False)
            if len(encoded) != 1:
                raise ValueError("选项符号必须是单个 token")
            ids.append(encoded[0])
        return tuple(ids)

    def _options(self, row, compiled, logits, field: str, index: int, ids: tuple[int, ...]):
        keys = [str(key) for key in row["questions"][field]["criteria"]]
        if len(keys) != len(compiled.symbols[field]) or len(keys) != len(ids):
            raise ValueError(f"{field} 选项数量和符号数量不一致")
        return keys, logits[index, list(ids)]


def warmup_request(image_path: str) -> dict[str, Any]:
    return {
        "state": {"instruction": "warmup", "step": 0},
        "questions": {
            "clause": {
                "type": "choice",
                "instructions": "Is the clause finished?",
                "criteria": {"continue": "not yet", "done": "finished"},
            },
            "waypoint": {
                "type": "choice",
                "instructions": "Pick one option.",
                "criteria": {"0": "go forward", "stop": "stop here"},
            },
        },
        "images": [image_path],
    }


def write_warmup_image() -> str:
    from PIL import Image

    handle = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    handle.close()
    Image.new("RGB", (224, 224), (128, 128, 128)).save(handle.name, quality=90)
    return handle.name
