"""Keep "chance of rising" consistent with "expected move".

The expected move is the source of truth:

- expected move < 0  -> probability of a higher close < 50, direction DOWN
- expected move > 0  -> probability of a higher close > 50, direction UP
- expected move = 0  -> probability 50, direction FLAT (no call)

``predicted_direction`` is always derived here, in code, from the expected
move. The model's own opinion of the direction is never used.
"""

import json
import math
import re

UP, DOWN, FLAT = "UP", "DOWN", "FLAT"
DIRECTIONS = (UP, DOWN, FLAT)
MOVE_DECIMALS = 2

CONSISTENCY_RULE = """
Consistency rule (mandatory). The expected move decides the direction, and the
probability of a higher close must agree with it:
- expected move < 0  => probability of a higher close MUST be below 50
- expected move > 0  => probability of a higher close MUST be above 50
- expected move = 0  => probability of a higher close MUST be exactly 50
For example, a 55% chance of a higher close with an expected move of -1.5% is
contradictory and not allowed.
""".strip()


def to_float(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def normalise_move(move):
    """Round the expected move the way reports show it, so the sign matches what readers see."""
    move = to_float(move)
    if move is None:
        return None
    move = round(move, MOVE_DECIMALS)
    return 0.0 if move == 0 else move


def direction_from_move(move):
    move = normalise_move(move)
    if move is None:
        return None
    if move > 0:
        return UP
    if move < 0:
        return DOWN
    return FLAT


def find_conflict(probability, move):
    """Describe the conflict between probability and move, or None when they agree."""
    probability = to_float(probability)
    move = normalise_move(move)
    if probability is None or move is None:
        return None
    if move < 0 and probability >= 50:
        return (f"expected move is {move}% (down) but the chance of a higher close is "
                f"{probability:g}%; it must be below 50")
    if move > 0 and probability <= 50:
        return (f"expected move is {move}% (up) but the chance of a higher close is "
                f"{probability:g}%; it must be above 50")
    if move == 0 and probability != 50:
        return (f"expected move is 0% but the chance of a higher close is "
                f"{probability:g}%; it must be exactly 50")
    return None


def corrected_probability(probability, move):
    """Probability forced onto the side of 50 the expected move implies."""
    probability = to_float(probability)
    move = normalise_move(move)
    if move < 0:
        return min(49.0, 100.0 - probability)
    if move > 0:
        return max(51.0, 100.0 - probability)
    return 50.0


def apply_direction(result, probability_key, move_key):
    """Correct ``result`` in place if needed and add ``predicted_direction``.

    Adds ``original_probability_percent`` and ``probability_adjusted: true``
    when the probability is corrected; ``probability_adjusted: false`` otherwise.
    """
    probability = to_float(result.get(probability_key))
    move = normalise_move(result.get(move_key))
    if probability is None or not 0 <= probability <= 100:
        raise ValueError(f"Missing or invalid {probability_key}")
    if move is None:
        raise ValueError(f"Missing or invalid {move_key}")
    result[move_key] = move
    result[probability_key] = probability
    result["probability_adjusted"] = False
    if find_conflict(probability, move):
        result["original_probability_percent"] = probability
        result[probability_key] = corrected_probability(probability, move)
        result["probability_adjusted"] = True
    result["predicted_direction"] = direction_from_move(move)
    return result


# ============================ BEDROCK ============================
def parse_model_json(text):
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


def extract_tool_input(response, tool_name):
    """The structured tool input from a Converse response; falls back to JSON in text."""
    content = response["output"]["message"]["content"]
    for block in content:
        tool_use = block.get("toolUse")
        if tool_use and tool_use.get("name") == tool_name:
            payload = tool_use.get("input")
            if isinstance(payload, str):
                payload = parse_model_json(payload)
            if isinstance(payload, dict):
                return payload
    text = "".join(block.get("text", "") for block in content if "text" in block)
    payload = parse_model_json(text)
    if not isinstance(payload, dict):
        raise ValueError("Bedrock response was not a JSON object")
    return payload


def converse_structured(bedrock, model_id, system_prompt, user_prompt, tool_spec, max_tokens):
    tool_name = tool_spec["toolSpec"]["name"]
    response = bedrock.converse(
        modelId=model_id,
        system=[{"text": system_prompt}],
        messages=[{"role": "user", "content": [{"text": user_prompt}]}],
        toolConfig={"tools": [tool_spec], "toolChoice": {"tool": {"name": tool_name}}},
        inferenceConfig={"maxTokens": max_tokens, "temperature": 0.1},
    )
    return extract_tool_input(response, tool_name)


def ask_consistent(bedrock, model_id, system_prompt, user_prompt, tool_spec, max_tokens,
                   probability_key, move_key, log=print):
    """Call Bedrock, retry once if probability and move conflict, then correct in code.

    Returns the model output with ``predicted_direction`` and the adjustment
    fields set (see ``apply_direction``). Also sets ``consistency_retry``.
    """
    result = converse_structured(bedrock, model_id, system_prompt, user_prompt, tool_spec, max_tokens)
    conflict = find_conflict(result.get(probability_key), result.get(move_key))
    retried = False
    if conflict:
        retried = True
        log(f"Consistency conflict ({conflict}); retrying once")
        retry_prompt = (
            f"{user_prompt}\n\nYour previous answer was rejected: {conflict}. "
            f"{CONSISTENCY_RULE}\nAnswer again, keeping the probability and the expected move consistent."
        )
        try:
            result = converse_structured(bedrock, model_id, system_prompt, retry_prompt, tool_spec, max_tokens)
        except Exception as exc:
            # Keep the first answer; it is corrected in code below.
            log(f"Consistency retry failed: {exc}")
        conflict = find_conflict(result.get(probability_key), result.get(move_key))
        if conflict:
            log(f"Still inconsistent after retry ({conflict}); correcting probability in code")
    apply_direction(result, probability_key, move_key)
    result["consistency_retry"] = retried
    return result
