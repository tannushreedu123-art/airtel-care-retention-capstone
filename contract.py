import json
import re


CONTRACT = {
    "reasoning": {
        "type": "string",
        "description": "one sentence",
    },
    "customer_name": {
        "type": ["string", "null"],
    },
    "product": {
        "type": ["string", "null"],
    },
    "issue_type": {
        "type": "string",
        "allowed": ["billing", "technical", "cancellation", "other"],
    },
    "urgency": {
        "type": "string",
        "allowed": ["urgent", "normal", "low"],
    },
    "refund_requested": {
        "type": "boolean",
    },
    "amount_inr": {
        "type": ["number", "null"],
    },
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    prompt = [
        "Write only valid JSON following this contract.",
        "CONTRACT:",
        json.dumps(CONTRACT, indent=2),
    ]

    if feedback:
        prompt.append(feedback)

    prompt.append("MESSAGE: " + clean_for_prompt(text))
    return "\n".join(prompt)


def parse(raw):
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("parse: response is not valid JSON") from exc

    if not isinstance(result, dict):
        raise ValueError("parse: response must be a JSON object")

    return result


def check(result):
    problems = []

    if not isinstance(result, dict):
        return ["response must be a JSON object"]

    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key: {key}")
            continue

        value = result[key]
        expected_types = rule["type"]
        if isinstance(expected_types, str):
            expected_types = [expected_types]

        valid = False

        for expected in expected_types:
            if expected == "string" and isinstance(value, str):
                valid = True
            elif expected == "null" and value is None:
                valid = True
            elif expected == "boolean" and isinstance(value, bool):
                valid = True
            elif (
                expected == "number"
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            ):
                valid = True

        if not valid:
            problems.append(f"wrong type: {key}")
            continue

        if "allowed" in rule and value not in rule["allowed"]:
            problems.append(f"invalid value for {key}: {value}")

        if key == "reasoning" and isinstance(value, str):
            sentence_count = len(
                re.findall(r"[.!?](?:\s|$)", value.strip())
            )
            if not value.strip() or sentence_count != 1:
                problems.append("reasoning must be one sentence")

    for key in result:
        if key not in CONTRACT:
            problems.append(f"unexpected key: {key}")

    return problems
