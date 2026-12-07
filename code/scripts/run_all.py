"""一键复现全部实验：数据构建 → 训练 → 评测 → 表格/示例数据。

用法::

    python scripts/run_all.py            # 完整规模（契约要求 ≤5 min）
    python scripts/run_all.py --quick    # 快速验证（≤2 min，输出到 _work/engine/quick/）

流程与耗时（CPU，参考值见 README）：数据构建约 60–90 s，训练约 5–10 s，
评测约 30–40 s。终端输出另存 ``_work/engine/run_log.txt``。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROG_DIR = Path(__file__).resolve().parents[1]
if str(PROG_DIR) not in sys.path:
    sys.path.insert(0, str(PROG_DIR))

import make_dataset  # noqa: E402  （同目录脚本）
import run_eval  # noqa: E402
import train  # noqa: E402
from navchoice.config import output_dirs  # noqa: E402


class _Tee:
    """把标准输出同时写到终端与日志文件。"""

    def __init__(self, path: Path) -> None:
        self.file = path.open("w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text: str) -> int:
        self.stdout.write(text)
        self.file.write(text)
        return len(text)

    def flush(self) -> None:
        self.stdout.flush()
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def main(argv: list[str] | None = None) -> None:
    """顺序执行数据 → 训练 → 评测三个阶段。"""
    parser = argparse.ArgumentParser(description="一键复现 CWP+Jev 闭环实验")
    parser.add_argument("--quick", action="store_true", help="快速模式（≤2 min）")
    parser.add_argument("--verbose", action="store_true", help="输出更多日志")
    args = parser.parse_args(argv)
    passed = ["--quick"] if args.quick else []
    if args.verbose:
        passed.append("--verbose")
    dirs = output_dirs(args.quick)
    log_path = dirs["engine"] / "run_log.txt"
    tee = _Tee(log_path)
    sys.stdout = tee
    t_all = time.perf_counter()
    try:
        print("=" * 78)
        print(f"PolarNav-Sim / CWP+Jev 一键复现（{'quick' if args.quick else 'full'}）")
        print("=" * 78)
        t0 = time.perf_counter()
        stats = make_dataset.main(passed)
        t1 = time.perf_counter()
        summary = train.main(passed)
        t2 = time.perf_counter()
        eval_summary = run_eval.main(passed)
        t3 = time.perf_counter()
        total = time.perf_counter() - t_all
        print("-" * 78)
        print(f"[run_all] 数据 {t1 - t0:.1f}s | 训练 {t2 - t1:.1f}s | "
              f"评测 {t3 - t2:.1f}s | 总计 {total:.1f}s")
        print(f"[run_all] 训练情节 {stats['n_train_episodes']} / hop 对 "
              f"{stats['n_train_pairs']} / 参数 {summary['n_params_total']}")
        main_rows = eval_summary.get("main_results", [])
        if main_rows:
            full = next(r for r in main_rows if r["method"] == "full")
            print(f"[run_all] 主结果 SR={full['SR']:.3f} SPL={full['SPL']:.3f} "
                  f"NE={full['NE']:.2f} OS={full['OS']:.3f}")
        gate = eval_summary.get("gate", {})
        print(f"[run_all] 门控 hold={gate.get('n_hold', 0)}/"
              f"{gate.get('n_retained', 0)} ({gate.get('hold_rate', 0):.3f})，"
              f"rejected-stop={gate.get('n_rejected_stop', 0)}"
              f"（{gate.get('rejected_stop_rate', 0):.4f}）")
        print(f"[run_all] 输出目录：{dirs['tables']} / {dirs['sim']}")
        print(f"[run_all] 总用时 {total:.1f}s，日志 {log_path}")
        print("[run_all] 完成 ✔")
    finally:
        sys.stdout = tee.stdout
        tee.close()


if __name__ == "__main__":
    main()
