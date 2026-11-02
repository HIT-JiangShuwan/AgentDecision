"""Forward AgentDecision requests to PanoVLN's native predictor."""

from __future__ import annotations

import json
import os
import sys
import traceback

sys.path.insert(0, os.environ.get("PANOVLN_ROOT", "/data/yinxin/PanoVLN"))


def main() -> None:
    response = os.fdopen(int(os.environ["JEV_RESPONSE_FD"]), "w", buffering=1)
    try:
        from realworld.panovln.config import InferenceConfig
        from realworld.panovln.inference import PanoVLNPredictor
        from realworld.panovln.waypoint_choice import build_choice_messages, choice_response
        from src.train.data.data import build_vln_image_selection, build_vln_user_content

        predictor = PanoVLNPredictor(InferenceConfig(
            model_path=os.environ.get("PANOVLN_CHECKPOINT", "/data/yinxin/models/PanoVLN"),
            attn_implementation=os.environ.get("PANOVLN_ATTN", "sdpa"),
        ))
        response.write(json.dumps({"ready": True, "speed": {
            "erp_bottom_crop_degrees": predictor.erp_bottom_crop_degrees,
        }}) + "\n")
    except Exception:
        response.write(json.dumps({"ready": False, "error": traceback.format_exc()}) + "\n")
        raise

    for line in sys.stdin:
        message = json.loads(line)
        if message.get("cmd") == "close":
            break
        try:
            request = message["request"]
            if len(request.get("images", [])) != 1:
                raise ValueError("Exactly one annotated current panorama is required")
            history = request.get("panovln_rgb_history")
            if not isinstance(history, list) or not history:
                raise ValueError("PanoVLN RGB history must include the current frame")
            selected = build_vln_image_selection(len(history) - 1, len(history) - 1)
            images = [history[index] for index in selected]
            images[-1] = request["images"][0]
            messages, keys = build_choice_messages(request, len(images), build_vln_user_content)
            prediction = predictor.predict(request["state"]["instruction"], images,
                                           messages=messages, parse_actions=False)
            result = choice_response(prediction.raw_text, keys)
            result.update({
                "generated_text": prediction.generated_text,
                "prompt_images": prediction.prompt_images,
                "prompt_messages": messages,
                "selected_history_indices": selected,
                "timing": {"inference_ms": 1000 * prediction.inference_s},
                "usage": {"input_tokens": prediction.input_tokens, "decision_count": 1},
            })
            payload = {"id": message["id"], "ok": True, "response": result}
        except Exception:
            payload = {"id": message.get("id"), "ok": False, "error": traceback.format_exc()}
        response.write(json.dumps(payload) + "\n")


if __name__ == "__main__":
    main()
