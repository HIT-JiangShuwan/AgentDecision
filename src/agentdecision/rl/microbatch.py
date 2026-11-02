from __future__ import annotations

import os
import queue
import threading
import time
from concurrent.futures import Future
from typing import Any


class PolicyMicrobatcher:
    def __init__(self, policy: Any) -> None:
        self.policy = policy
        self.reuse_anchor = getattr(policy, 'reuse_anchor', True)
        self.max_size = int(os.environ.get('RL_MICROBATCH_SIZE', '3'))
        self.wait_seconds = float(os.environ.get('RL_MICROBATCH_WAIT_MS', '30')) / 1000
        if self.max_size < 1 or self.wait_seconds < 0:
            raise ValueError('RL_MICROBATCH_SIZE 必须大于 0，RL_MICROBATCH_WAIT_MS 必须非负')
        self.queue: queue.Queue[Any] = queue.Queue()
        self.requests = 0
        self.forward_requests = 0
        self.forward_batches = 0
        self.max_forward_batch = 0
        self.last_report = time.monotonic()
        self.thread = threading.Thread(target=self._serve, name='rl-policy-microbatch')
        self.thread.start()

    def submit(self, request: dict[str, Any], temperature: float,
               cache: dict[str, Any] | None, key: str | None) -> Any:
        future: Future[Any] = Future()
        self.queue.put((request, temperature, cache, key, future))
        return future.result()

    def close(self) -> None:
        self.queue.put(None)
        self.thread.join()

    def metrics(self) -> dict[str, int | float]:
        return {
            'policy_requests': self.requests,
            'policy_forward_requests': self.forward_requests,
            'policy_forward_batches': self.forward_batches,
            'policy_mean_batch_size': self.forward_requests / max(1, self.forward_batches),
            'policy_max_batch_size': self.max_forward_batch,
        }

    def _serve(self) -> None:
        while True:
            first = self.queue.get()
            if first is None:
                return
            jobs = [first]
            deadline = time.monotonic() + self.wait_seconds
            while len(jobs) < self.max_size:
                try:
                    item = self.queue.get(timeout=max(0.0, deadline - time.monotonic()))
                except queue.Empty:
                    break
                if item is None:
                    self.queue.put(None)
                    break
                jobs.append(item)
            misses = sum(not (cache is not None and key is not None and key in cache)
                         for _, _, cache, key, _ in jobs)
            try:
                results = self.policy.score_batch([job[:4] for job in jobs])
                if len(results) != len(jobs):
                    raise RuntimeError('策略微批返回数量不匹配')
                self.requests += len(jobs)
                if misses:
                    self.forward_requests += misses
                    self.forward_batches += 1
                    self.max_forward_batch = max(self.max_forward_batch, misses)
                now = time.monotonic()
                if now - self.last_report >= 60:
                    print(f'RL policy microbatch: {self.metrics()}', flush=True)
                    self.last_report = now
                for job, result in zip(jobs, results):
                    job[4].set_result(result)
            except Exception as exc:
                for job in jobs:
                    job[4].set_exception(exc)
