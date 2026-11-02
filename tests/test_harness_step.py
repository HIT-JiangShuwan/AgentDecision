"""离线走完：可行性点 → 记忆截断 → skill/请求 → 选点 → 写回记忆。"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentdecision.agent import AgentConfig, DecisionAgent
from agentdecision.backends import (
    AdapterWaypointSource,
    ScriptedDecisionModel,
    StubDecisionModel,
    StubWaypointSource,
    WaypointSource,
)
from agentdecision.candidates import coerce_points, points_from_heatmap
from agentdecision.memory import EpisodeMemory
from agentdecision.schema import NUM_ANGLES, NUM_DIST, Observation


def _agent(root: Path, source: WaypointSource, model) -> DecisionAgent:
    return DecisionAgent(
        source,
        model,
        AgentConfig(memory_root=root, skills_root=ROOT / "skills", max_select_attempts=2),
    )


def _compile(request: dict):
    path = Path("/data/yinxin/Intern-Decision/src/inputs/schema.py")
    spec = importlib.util.spec_from_file_location("intern_decision_schema", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.compile_row(request, include_targets=False)


class HarnessStepTest(unittest.TestCase):
    def test_stub_step_truncates_memory_and_skills(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episode = root / "ep" / "memory.json"
            episode.parent.mkdir(parents=True)
            scene = "PREFIX-MARKER " + ("x" * 5000) + " TAIL-MARKER"
            selected = [
                {"step": index, "i": 0, "d": 9.87 if index == 0 else index, "deg": 0.0, "note": "OLD-MARKER"}
                for index in range(30)
            ]
            episode.write_text(
                json.dumps(
                    {
                        "episode_id": "ep",
                        "instruction_digest": "old",
                        "scene_summary": scene,
                        "selected": selected,
                        "failures": [],
                        "turn_count": 30,
                        "OLD-MARKER": "history",
                    }
                ),
                encoding="utf-8",
            )
            source = StubWaypointSource()
            model = StubDecisionModel()
            agent = _agent(root, source, model)
            instruction = "INSTR " + ("Z" * 20000)
            decision = agent.step(
                Observation(
                    episode_id="ep",
                    instruction=instruction,
                    step_id=30,
                    position=(0.0, 1.25, 0.0),
                    forward=(0.0, 0.0, -1.0),
                )
            )
            request = agent.last_request
            assert request is not None
            blob = json.dumps(request, ensure_ascii=False)
            self.assertEqual(decision.index, 0)
            self.assertFalse(decision.stop)
            self.assertEqual(decision.turns[0].name, "feasibility")
            self.assertEqual(decision.turns[1].name, "select")
            self.assertEqual(source.calls, 1)
            self.assertEqual(model.calls, 1)
            self.assertLessEqual(len(request["state"]["instruction"]), 280)
            self.assertEqual(list(request["questions"]), ["waypoint"])
            self.assertNotIn("clause", request["questions"])
            self.assertNotIn("candidates", request["state"])
            self.assertNotIn("scene", request["state"])
            self.assertNotIn("selected", request["state"])
            self.assertNotIn("9.87", blob)
            self.assertNotIn("OLD-MARKER", blob)
            self.assertNotIn("PREFIX-MARKER", blob)
            self.assertNotIn("<decision>", blob)
            self.assertNotIn("This is the last clause.", blob)
            self.assertIn("Follow the instruction.", blob)
            self.assertLess(decision.prompt_chars, 2500)
            self.assertIsNotNone(decision.world)
            self.assertAlmostEqual(decision.world[0], 0.0, places=6)
            self.assertAlmostEqual(decision.world[1], 1.25, places=6)
            self.assertAlmostEqual(decision.world[2], -1.0, places=6)
            stored = json.loads(episode.read_text(encoding="utf-8"))
            self.assertLessEqual(len(stored["selected"]), 24)
            self.assertNotIn("OLD-MARKER", episode.read_text(encoding="utf-8"))
            self.assertNotIn("candidates", stored)
            compiled = _compile(request)
            self.assertEqual(compiled.fields, ("waypoint",))
            self.assertEqual(len(compiled.symbols["waypoint"]), 4)
            self.assertIn("history", request["state"])
            self.assertEqual(list(request["state"]["history"][0]), ["d", "deg"])

            agent.record_failure(decision.index, "collision", 0.0)
            decision = agent.step(Observation(episode_id="ep", instruction="go on", step_id=31))
            after = json.dumps(agent.last_request, ensure_ascii=False)
            self.assertNotIn("This is the last clause.", after)
            self.assertEqual(decision.phase, "select")
            self.assertEqual(source.calls, 2)
            self.assertEqual(model.calls, 2)

            again = _agent(root, StubWaypointSource(), StubDecisionModel())
            follow = again.step(Observation(episode_id="ep", instruction="go on", step_id=32))
            assert again.last_request is not None
            self.assertIn("history", again.last_request["state"])
            self.assertLess(follow.prompt_chars, 2500)

    def test_select_retry_does_not_rerun_waypoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = StubWaypointSource()
            model = ScriptedDecisionModel(["nope", "1"])
            agent = _agent(Path(tmp), source, model)
            decision = agent.step(Observation(episode_id="retry", instruction="go", step_id=0))
            self.assertEqual(decision.index, 1)
            self.assertFalse(decision.fallback)
            self.assertEqual(source.calls, 1)
            self.assertEqual(model.calls, 2)
            self.assertEqual(decision.turns[1].attempts, 2)
            assert agent.last_request is not None
            self.assertEqual(agent.last_request["state"]["retry"], "invalid:nope")

    def test_exhausted_select_falls_back_without_extra_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = StubWaypointSource()
            model = ScriptedDecisionModel(["nope", "still-no"])
            agent = _agent(Path(tmp), source, model)
            decision = agent.step(Observation(episode_id="fall", instruction="go", step_id=0))
            self.assertTrue(decision.fallback)
            self.assertEqual(decision.index, 0)
            self.assertEqual(source.calls, 1)
            self.assertEqual(model.calls, 2)
            self.assertIn("选点重试已用尽", decision.explanation)

    def test_empty_waypoints_do_not_call_the_decision_model(self) -> None:
        class Empty(WaypointSource):
            def generate(self, observation: Observation):
                del observation
                return []

        with tempfile.TemporaryDirectory() as tmp:
            source = Empty()
            model = StubDecisionModel()
            agent = _agent(Path(tmp), source, model)
            with self.assertRaises(Exception):
                agent.step(Observation(episode_id="empty", instruction="go"))
            self.assertEqual(source.calls, 2)
            self.assertEqual(model.calls, 0)

    def test_heatmap_and_tuple_match_cwp_bins(self) -> None:
        logits = [[0.0 for _ in range(NUM_DIST)] for _ in range(NUM_ANGLES)]
        logits[10][2] = 40.0
        points = points_from_heatmap(logits)
        best = max(points, key=lambda point: point.score)
        self.assertEqual(best.angle_idx, 10)
        self.assertEqual(best.dist_idx, 2)
        self.assertAlmostEqual(best.distance_m, 0.75)
        self.assertEqual(best.view_idx, 11)
        decoded = coerce_points([(1.0, 2 * math.pi, 0.21)])
        self.assertEqual(decoded[0].angle_idx, 0)
        self.assertEqual(decoded[0].dist_idx, 3)
        self.assertAlmostEqual(decoded[0].forward_m, 1.0)
        self.assertAlmostEqual(decoded[0].left_m, 0.0, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            source = AdapterWaypointSource()
            agent = _agent(Path(tmp), source, StubDecisionModel())
            decision = agent.step(
                Observation(episode_id="heat", instruction="go", step_id=0, heatmap=logits)
            )
            self.assertEqual(source.calls, 0)
            self.assertEqual(decision.index, best.index)
            with self.assertRaises(Exception):
                agent.step(Observation(episode_id="heat", instruction="go", step_id=1))
            self.assertEqual(source.calls, 1)

    def test_stop_skill_and_memory_strip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            memory = EpisodeMemory(root / "ep" / "memory.json")
            memory.load_or_create("ep", "go")
            memory.durable["selected"] = [{"step": index, "i": 1, "d": 1.0, "deg": 0.0, "note": "OLD-MARKER"} for index in range(30)]
            memory._truncate()
            self.assertEqual(len(memory.durable["selected"]), 24)
            self.assertTrue(all("note" not in row for row in memory.durable["selected"]))
            agent = _agent(root, StubWaypointSource(), StubDecisionModel())
            agent.step(Observation(episode_id="ep", instruction="stop here", step_id=0))
            assert agent.last_request is not None
            text = json.dumps(agent.last_request, ensure_ascii=False)
            self.assertIn("Follow the instruction.", text)
            self.assertNotIn("This is the last clause.", text)
            self.assertNotIn("Follow the active clause.", text)

    def test_stop_is_not_gated_by_clause(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model = ScriptedDecisionModel(["stop"], clauses=["continue"])
            agent = _agent(Path(tmp), StubWaypointSource(), model)
            decision = agent.step(
                Observation(
                    episode_id="clauses",
                    instruction="Go to the hall. Stop near the chair.",
                    step_id=0,
                    position=(0.0, 0.0, 0.0),
                    forward=(0.0, 0.0, -1.0),
                )
            )
            self.assertTrue(decision.stop)
            self.assertFalse(decision.hold)
            self.assertIsNone(decision.index)
            assert agent.last_request is not None
            self.assertNotIn("clause", agent.last_request["questions"])

    def test_stop_does_not_need_done_clause(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            accepted = _agent(Path(tmp), StubWaypointSource(), ScriptedDecisionModel(["stop"], clauses=["continue"]))
            decision = accepted.step(Observation(episode_id="done", instruction="Stop near the chair.", step_id=0))
            self.assertTrue(decision.stop)
            self.assertFalse(decision.hold)

    def test_three_failures_then_forced_turn_clears_streak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = _agent(Path(tmp), StubWaypointSource(), StubDecisionModel())
            agent.reset("spin", "Go to the hall. Stop near the chair.")
            agent.step(Observation(episode_id="spin", instruction="Go to the hall. Stop near the chair.", step_id=0))
            for _ in range(3):
                agent.record_failure(0, "no_progress", 10.0)
            assert agent.memory is not None
            self.assertEqual(agent.memory.failure_streak, 3)
            agent.note_forced_turn(0.0, False)
            self.assertEqual(agent.memory.failure_streak, 0)
            self.assertEqual(agent.memory.last_reason(), "forced_turn")
            request_phase = agent.step(
                Observation(episode_id="spin", instruction="Go to the hall. Stop near the chair.", step_id=1)
            )
            self.assertEqual(request_phase.phase, "select")

    def test_failure_does_not_switch_to_recover_skill(self) -> None:
        from agentdecision.skills import phase_for

        self.assertEqual(phase_for(last_reason="collision", on_last_clause=False), "select")
        self.assertEqual(phase_for(last_reason="no_progress", on_last_clause=True), "select")
        self.assertNotEqual(phase_for(last_reason="collision", on_last_clause=False), "recover")

    def test_00_import_does_not_load_torch(self) -> None:
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
