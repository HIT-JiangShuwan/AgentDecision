"""父进程：Habitat 子进程采样，本进程用联合对数概率做一轮锚点更新。"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from .branch import GROUP, assign_workers
from .holdout import load_progress
from .microbatch import PolicyMicrobatcher
from .policy import DecisionPolicy, request_fingerprint
from .pool import LANGUAGES, select_train_rows
from .rollout import response_from_labels

_ENCODE_LOCK = threading.Lock()
_SAMPLE_LOCK = threading.Lock()

_NAV = os.environ.get(
    "INTERNAV_PYTHON",
    "/home/yinxin/miniconda3/envs/internnav_vlnce/bin/python",
)
_ROOT = Path(__file__).resolve().parents[3]


def run_round(
    *,
    policy: DecisionPolicy,
    progress: Path,
    output: Path,
    habitat_gpus: list[int],
    limit: int,
    seed: int,
    epochs: int,
    rxr_lang: str = 'en',
    group_size: int = GROUP,
    anchors_per_episode: int = 4,
    max_decisions: int = 120,
    max_approx_kl: float = 0.2,
    max_clip_fraction: float = 0.5,
) -> dict[str, Any]:
    import random

    rows = load_progress(progress)
    chosen = select_train_rows(rows, limit, random.Random(seed), rxr_lang)
    if not chosen:
        raise RuntimeError("训练池里没有通过率落在 (0.1, 0.9) 的 episode")
    buckets = assign_workers(chosen, len(habitat_gpus))
    if not habitat_gpus:
        raise ValueError('至少需要一个 Habitat GPU')
    procs = []
    try:
        for gpu in habitat_gpus:
            procs.append(_spawn(output / f"gpu{gpu}", gpu, rxr_lang, anchors_per_episode, max_decisions))
        for proc in procs:
            ready = _read(proc)
            if ready.get("cmd") != "ready":
                raise RuntimeError(f"Habitat worker 没有就绪: {ready}")
        collected: list[dict[str, Any]] = []
        entropies: list[float] = []
        gathered = threading.Lock()
        errors: list[Exception] = []

        batcher = PolicyMicrobatcher(policy)

        def _worker(proc: subprocess.Popen[str], bucket: list[dict[str, Any]]) -> None:
            try:
                found, scored = _collect(proc, batcher, bucket, group_size)
                with gathered:
                    collected.extend(found)
                    entropies.extend(scored)
            except Exception as exc:
                with gathered:
                    errors.append(exc)

        threads = [
            threading.Thread(target=_worker, args=(proc, bucket))
            for proc, bucket in zip(procs, buckets)
            if bucket
        ]
        collection_started = time.perf_counter()
        try:
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        finally:
            batcher.close()
        collection_seconds = time.perf_counter() - collection_started
        if errors:
            raise RuntimeError(f'Habitat 采样失败，取消本轮更新: {errors[0]}') from errors[0]
        examples = [row for row in collected if "request" in row]
        branches = [row for row in collected if "success" in row]
        groups = sum(1 for row in collected if row.get("valid_group"))
        cache_hits = sum(int(row.get("anchor_cache_hits", 0)) for row in collected)
        cache_misses = sum(int(row.get("anchor_cache_misses", 0)) for row in collected)
        if not examples:
            _drop_images(output)
            return {
                "episodes": len(chosen),
                'r2r_episodes': sum(row['dataset'] == 'r2r' for row in chosen),
                'rxr_episodes': sum(row['dataset'] == 'rxr' for row in chosen),
                "examples": 0,
                "updated": False,
                "valid_groups": groups,
                "anchor_cache_hits": cache_hits,
                "anchor_cache_misses": cache_misses,
                "collection_seconds": collection_seconds,
                **batcher.metrics(),
                "entropy": _mean_values(entropies),
                "reason": "有效组数为 0",
            }
        update_started = time.perf_counter()
        metrics = policy.update(examples, epochs=epochs, max_approx_kl=max_approx_kl,
                                max_clip_fraction=max_clip_fraction)
        update_seconds = time.perf_counter() - update_started
        _drop_images(output)
        return {
            "episodes": len(chosen),
            'r2r_episodes': sum(row['dataset'] == 'r2r' for row in chosen),
            'rxr_episodes': sum(row['dataset'] == 'rxr' for row in chosen),
            "examples": len(examples),
            "updated": True,
            "valid_groups": groups,
            "anchor_cache_hits": cache_hits,
            "anchor_cache_misses": cache_misses,
            "collection_seconds": collection_seconds,
            **batcher.metrics(),
            "update_seconds": update_seconds,
            "SR": _mean(branches, "success"),
            "NE": _mean(branches, "geo_end_m"),
            "steps": _mean(branches, "steps"),
            "ne_penalty": _mean(branches, "ne_penalty"),
            "step_penalty": _mean(branches, "step_penalty"),
            "entropy": _mean_values(entropies),
            **metrics,
        }
    finally:
        for proc in procs:
            _close(proc)


def _spawn(output: Path, habitat_gpu: int, rxr_lang: str = 'en',
           anchors_per_episode: int = 4, max_decisions: int = 120) -> subprocess.Popen[str]:
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(habitat_gpu)
    env["PYTHONPATH"] = str(_ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    log = (output / "worker.log").open("w", encoding="utf-8")
    try:
        return subprocess.Popen(
            [_NAV, "-m", "agentdecision.rl.rollout", "--output", str(output / "rollout"),
             "--rxr-lang", rxr_lang, '--anchors-per-episode', str(anchors_per_episode),
             '--max-decisions', str(max_decisions)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            bufsize=1,
            env=env,
        )
    finally:
        log.close()


def _drive(
    proc: subprocess.Popen[str],
    policy: DecisionPolicy,
    command: dict[str, Any],
    entropies: list[float] | None = None,
    anchor_cache: dict[str, Any] | None = None,
    cache_stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(command, ensure_ascii=False) + "\n")
    proc.stdin.flush()
    first_score = True
    while True:
        message = _read(proc)
        if message.get("cmd") != "score":
            return message
        request = message["request"]
        key = request_fingerprint(request) if first_score and anchor_cache is not None else None
        first_score = False
        hit = key is not None and key in anchor_cache
        if cache_stats is not None and key is not None:
            cache_stats["hits" if hit else "misses"] += 1
        temperature = float(message["temperature"])
        if isinstance(policy, PolicyMicrobatcher):
            labels, logprob, probabilities, entropy = policy.submit(request, temperature, anchor_cache, key)
        else:
            prepared = None
            if not hit:
                with _ENCODE_LOCK:
                    prepared = policy.prepare(request)
            with _SAMPLE_LOCK:
                if key is not None:
                    labels, logprob, probabilities, entropy = policy.score(
                        prepared, request, temperature=temperature, cache=anchor_cache, cache_key=key
                    )
                else:
                    labels, logprob, probabilities, entropy = policy.score(prepared, request, temperature=temperature)
        if entropies is not None and abs(temperature - 1.0) < 1e-6:
            entropies.append(entropy)
        reply = {
            "response": response_from_labels(labels, probabilities),
            "old_logprob": logprob,
            "label": labels,
        }
        proc.stdin.write(json.dumps(reply, ensure_ascii=False) + "\n")
        proc.stdin.flush()


def _read(proc: subprocess.Popen[str]) -> dict[str, Any]:
    assert proc.stdout is not None
    line = proc.stdout.readline()
    if not line:
        err = ""
        if proc.stderr is not None:
            err = proc.stderr.read()[-1500:]
        raise RuntimeError(f"Habitat worker 退出 code={proc.poll()} {err}")
    return json.loads(line)


def _close(proc: subprocess.Popen[str]) -> None:
    try:
        if proc.stdin is not None:
            proc.stdin.write(json.dumps({"cmd": "close"}) + "\n")
            proc.stdin.flush()
    except (BrokenPipeError, OSError):
        pass
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    if proc.stdin is not None:
        proc.stdin.close()
    if proc.stdout is not None:
        proc.stdout.close()


def _collect(
    proc: subprocess.Popen[str],
    policy: DecisionPolicy,
    rows: list[dict[str, Any]],
    group_size: int = GROUP,
) -> tuple[list[dict[str, Any]], list[float]]:
    from .branch import group_advantages

    found: list[dict[str, Any]] = []
    entropies: list[float] = []
    for row in rows:
        command = {
            "cmd": "greedy",
            "dataset": row["dataset"],
            "split": row["split"],
            "scene_id": row["scene_id"],
            "episode_id": int(row["episode_id"]),
        }
        done = _drive(proc, policy, command, entropies)
        if done.get("cmd") != "episode_done":
            raise RuntimeError(f"贪心轨迹失败: {done}")
        for anchor in done.get("anchors") or []:
            rewards = []
            group = []
            anchor_cache: dict[str, Any] | None = {} if getattr(policy, "reuse_anchor", True) else None
            cache_stats = {"hits": 0, "misses": 0}
            for index in range(group_size):
                branch = _drive(
                    proc,
                    policy,
                    {
                        "cmd": "branch",
                        "dataset": command["dataset"],
                        "split": command["split"],
                        "scene_id": row["scene_id"],
                        "episode_id": int(row["episode_id"]),
                        "snap_id": anchor["snap_id"],
                        "geo_m": anchor["geo_m"],
                        "group_index": index,
                    },
                    entropies,
                    anchor_cache,
                    cache_stats,
                )
                if branch.get("cmd") != "branch_done" or branch.get("request") is None or branch.get("label") is None:
                    raise RuntimeError(f'不完整的分支，取消本轮更新: {branch}')
                rewards.append(float(branch["reward"]))
                group.append(branch)
            advantages = group_advantages(rewards)
            found.append({"valid_group": advantages is not None,
                          "anchor_cache_hits": cache_stats["hits"],
                          "anchor_cache_misses": cache_stats["misses"]})
            if advantages is None:
                continue
            for branch, advantage in zip(group, advantages):
                found.append(
                    {
                        "request": branch["request"],
                        "label": branch["label"],
                        "old_logprob": float(branch["old_logprob"]),
                        "advantage": float(advantage),
                        "success": float(branch["success"]),
                        "geo_end_m": float(branch.get("geo_end_m") or 0.0),
                        "steps": float(branch.get("steps") or 0.0),
                        "ne_penalty": float(branch.get("ne_penalty") or 0.0),
                        "step_penalty": float(branch.get("step_penalty") or 0.0),
                    }
                )
    return found, entropies


def _drop_images(output: Path) -> None:
    for path in output.rglob("images"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


def _mean_values(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows if key in row]
    if not values:
        return 0.0
    return sum(values) / len(values)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="多轮锚点组优势更新")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--progress", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--habitat-gpus", default="0,1,2,3")
    parser.add_argument("--rounds", type=int, default=88)
    parser.add_argument("--start-round", type=int, default=0)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-8)
    parser.add_argument('--rxr-lang', choices=tuple(LANGUAGES), default='en')
    parser.add_argument('--group-size', type=int, default=GROUP)
    parser.add_argument('--anchors-per-episode', type=int, default=4)
    parser.add_argument('--max-decisions', type=int, default=120)
    parser.add_argument('--max-approx-kl', type=float, default=0.2)
    parser.add_argument('--max-clip-fraction', type=float, default=0.5)
    args = parser.parse_args(argv)
    if not 0 <= args.start_round < args.rounds:
        raise SystemExit(f"start-round 必须落在 [0, {args.rounds})")
    if args.limit < 1 or args.epochs < 1 or args.save_every < 1:
        raise SystemExit('limit、epochs 和 save-every 必须大于 0')
    if args.group_size < 2 or args.anchors_per_episode < 1 or args.max_decisions < 1:
        raise SystemExit('group-size 至少为 2，anchors-per-episode 和 max-decisions 必须大于 0')
    if args.lr <= 0 or args.max_approx_kl <= 0 or not 0 <= args.max_clip_fraction <= 1:
        raise SystemExit('lr 和 max-approx-kl 必须大于 0，max-clip-fraction 必须在 [0, 1]')
    gpus = [int(item) for item in args.habitat_gpus.split(",") if item.strip()]
    if not gpus or len(set(gpus)) != len(gpus):
        raise SystemExit('habitat-gpus 必须是非空且不重复的 GPU 列表')
    import random
    import torch

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if not select_train_rows(load_progress(args.progress), args.limit, random.Random(args.seed), args.rxr_lang):
        raise SystemExit('训练池中没有符合条件的 episode')
    output = Path(args.output)
    checkpoint = Path(args.checkpoint).resolve()
    if checkpoint == output.resolve() or output.resolve().is_relative_to(checkpoint):
        raise SystemExit('输出目录不能位于初始 checkpoint 中')
    output.mkdir(parents=True, exist_ok=True)
    for index in range(args.start_round, args.rounds):
        round_dir = output / f'round-{index}'
        if round_dir.exists():
            raise FileExistsError(f'不会覆盖已有采样目录: {round_dir}')
        finished = index - args.start_round + 1
        if finished % args.save_every == 0 or index == args.rounds - 1:
            dest = output / f'hf-round{index}'
            if dest.exists():
                raise FileExistsError(f'不会覆盖 checkpoint: {dest}')
    policy = DecisionPolicy(args.checkpoint, lr=args.lr, device="cuda")
    log = output / "rounds.jsonl"
    run = _open_wandb(args, gpus)
    updates_since_save = 0
    try:
        for index in range(args.start_round, args.rounds):
            report = run_round(
                policy=policy,
                progress=Path(args.progress),
                output=output / f"round-{index}",
                habitat_gpus=gpus,
                limit=args.limit,
                seed=args.seed + index,
                epochs=args.epochs,
                rxr_lang=args.rxr_lang,
                group_size=args.group_size,
                anchors_per_episode=args.anchors_per_episode,
                max_decisions=args.max_decisions,
                max_approx_kl=args.max_approx_kl,
                max_clip_fraction=args.max_clip_fraction,
            )
            report["round"] = index
            updates_since_save += int(report['updated'])
            finished = index - args.start_round + 1
            if updates_since_save and (finished % args.save_every == 0 or index == args.rounds - 1):
                dest = output / f"hf-round{index}"
                if dest.exists():
                    raise FileExistsError(f'不会覆盖 checkpoint: {dest}')
                policy.save(dest)
                updates_since_save = 0
            with log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(report, ensure_ascii=False) + "\n")
            print(json.dumps(report, ensure_ascii=False), flush=True)
            _log_wandb(run, report)
    finally:
        if run is not None:
            run.finish()


def _open_wandb(args: argparse.Namespace, gpus: list[int]) -> Any:
    if os.environ.get("WANDB_DISABLED") == "1":
        return None
    try:
        import wandb
    except ImportError as exc:
        print(f"wandb 未安装，跳过上传: {exc}", flush=True)
        return None
    return wandb.init(
        project=os.environ.get("WANDB_PROJECT", "agentdecision"),
        name=os.environ.get("WANDB_NAME", "rl-hf870-r2r-rxr-val-unseen"),
        job_type="rl",
        config={
            "checkpoint": args.checkpoint,
            "episodes_per_round": args.limit,
            "rounds": args.rounds,
            "epochs": args.epochs,
            "save_every": args.save_every,
            "lr": args.lr,
            "seed": args.seed,
            "habitat_gpus": gpus,
            "rxr_lang": args.rxr_lang,
            'group_size': args.group_size,
            'anchors_per_episode': args.anchors_per_episode,
            'max_decisions': args.max_decisions,
            'max_approx_kl': args.max_approx_kl,
            'max_clip_fraction': args.max_clip_fraction,
            'policy_microbatch_size': int(os.environ.get('RL_MICROBATCH_SIZE', '3')),
            'policy_microbatch_wait_ms': float(os.environ.get('RL_MICROBATCH_WAIT_MS', '30')),
            'cwp_batch_render': os.environ.get('CWP_BATCH_RENDER', '0') == '1',
        },
    )


def _log_wandb(run: Any, report: dict[str, Any]) -> None:
    if run is None:
        return
    payload = {}
    for key, value in report.items():
        if key == "round" or isinstance(value, bool):
            if isinstance(value, bool):
                payload[f"rl/{key}"] = int(value)
            continue
        if isinstance(value, (int, float)):
            payload[f"rl/{key}"] = value
    if payload:
        run.log(payload, step=int(report["round"]))


if __name__ == "__main__":
    main()
