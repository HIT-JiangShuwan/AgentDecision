"""跑一步：生成或读入可行性点，组装当前 skill，写出选点结果。"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .agent import build_agent
from .schema import Observation


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="用 stub 或 Intern-Decision 在 CWP 可行性点上选一步")
    parser.add_argument("--episode", default="demo")
    parser.add_argument("--instruction", default="Walk down the hall and stop near the chair.")
    parser.add_argument("--memory", default="runs")
    parser.add_argument("--points", help="JSON 列表，每项为 [distance_m, angle_ccw_rad, score]")
    parser.add_argument("--step", type=int, default=None)
    args = parser.parse_args(argv)
    points = None
    if args.points:
        points = json.loads(Path(args.points).read_text(encoding="utf-8"))
    agent = build_agent(args.memory)
    decision = agent.step(
        Observation(
            episode_id=args.episode,
            instruction=args.instruction,
            step_id=args.step,
            points=points,
        )
    )
    print(json.dumps(asdict(decision), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
