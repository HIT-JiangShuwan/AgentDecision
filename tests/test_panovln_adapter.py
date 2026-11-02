import math
import sys
import unittest

from PIL import Image

sys.path.append("/data/yinxin/PanoVLN")

from realworld.panovln.waypoint_choice import build_choice_messages, choice_response
from agentdecision.cwp_sft_agent import CwpSftAgent, build_sft_request, mapping_record
from agentdecision.candidates import coerce_points
from agentdecision.panovln_adapter import VisualChoiceModel, annotate_panorama, project_ground_marker, visual_request
from agentdecision.schema import Observation
from agentdecision import habitat_eval


def user_content(instruction, num_images):
    return ([{"type": "text", "text": instruction}]
            + [{"type": "image"} for _ in range(num_images)]
            + [{"type": "text", "text": "original action prompt"}])


class PanoVlnAdapterTest(unittest.TestCase):
    def setUp(self):
        self.points = coerce_points([(1.0, 0.0, 0.9), (0.5, math.pi / 2, 0.1)])
        self.request = build_sft_request(instruction="Turn left", step=1, history=[{"d": 1, "deg": 0}],
                                         points=self.points, image_path="image.png")

    def test_choice_prompt_keeps_state_and_image_count(self):
        request, translation = visual_request(self.request)
        messages, keys = build_choice_messages(request, 3, user_content)
        self.assertEqual(keys, ["1", "2", "STOP"])
        self.assertEqual(translation, {"1": "0", "2": "1", "STOP": "stop"})
        content = messages[1]["content"]
        self.assertEqual(sum(item["type"] == "image" for item in content), 3)
        self.assertIn('"instruction": "Turn left"', content[-1]["text"])
        self.assertIn("1: Image marker 1.", content[-1]["text"])
        self.assertIn("STOP:", content[-1]["text"])
        self.assertNotIn("original action prompt", content[-1]["text"])
        self.assertIn('"waypoint":"1"', messages[0]["content"][0]["text"])

    def test_direct_id_stop_and_mapping(self):
        for raw, expected in [('{"waypoint":"2"}', "1"), ('{"waypoint":"STOP"}', "stop")]:
            class Model:
                def predict(self, request):
                    return choice_response(raw, list(request["questions"]["waypoint"]["criteria"]))

            wrapper = VisualChoiceModel(Model())
            response = wrapper.predict(self.request)
            self.assertEqual(response["answers"]["waypoint"]["decision"], expected)
            self.assertEqual(mapping_record(self.request, response)["choice"], expected)
            agent = CwpSftAgent(wrapper)
            agent.reset("episode", "Turn left")
            decision = agent.step(Observation(episode_id="episode", instruction="Turn left",
                                              rgb_path="image.png", points=self.points))
            self.assertFalse(decision.fallback)
            self.assertEqual(decision.probabilities, {})
            self.assertEqual(decision.confidence, 0.0)
            self.assertEqual(decision.stop, expected == "stop")
            self.assertEqual(decision.index, None if expected == "stop" else int(expected))

    def test_invalid_outputs_preserved_without_choice(self):
        for raw in ("forward, left", '{"waypoint":"3"}', '{"waypoint":1}',
                    '{"waypoint":"1","extra":"x"}', "A"):
            result = choice_response(raw, ["1", "2", "STOP"])
            self.assertEqual(result["raw_text"], raw)
            self.assertEqual(result["answers"], {})
            self.assertIn("parse_error", result)

    def test_panorama_projection_and_crop(self):
        self.assertEqual(project_ground_marker(1.25, 0, 1280, 640), (640.0, 480.0))
        self.assertEqual(project_ground_marker(1.25, math.pi / 2, 1280, 640), (320.0, 480.0))
        image = Image.new("RGB", (1280, 640), "white")
        annotated, markers = annotate_panorama(image, [(0.25, math.pi, 0.1)])
        self.assertTrue(markers[0]["shifted_for_seam"])
        self.assertTrue(markers[0]["clipped_for_model_crop"])
        self.assertNotEqual(image.tobytes(), annotated.tobytes())
        self.assertEqual(markers[0]["label"], "1")

    def test_record_observations_after_each_atomic_action(self):
        class Sim:
            previous_step_collided = False

            def get_agent_state(self):
                class State:
                    position = [0, 0, 0]
                return State()

        class Env:
            def __init__(self):
                self._env = type("Inner", (), {"sim": Sim()})()

            def step(self, action):
                return {"action": action}, 0, False, {}

        recorded = []
        _, steps, _, _, _ = habitat_eval._apply_actions(
            Env(), [2, 1, 3], 0, 2, on_observation=recorded.append)
        self.assertEqual(steps, 2)
        self.assertEqual(recorded, [{"action": 2}, {"action": 1}])


if __name__ == "__main__":
    unittest.main()
