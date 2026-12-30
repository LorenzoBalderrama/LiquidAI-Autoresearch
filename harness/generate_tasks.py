import json
import random
import re

from harness.model import parse_json


def grams(request):
    text = " ".join(re.findall(r"\w+", request.casefold()))
    return {text[i : i + 3] for i in range(max(1, len(text) - 2))}


class Filter:
    def __init__(self, blocked):
        self.seen = [grams(t["request"]) for t in blocked]

    def overlaps(self, request):
        g = grams(request)
        return any(
            2 * len(g & other) >= 0.8 * (len(g) + len(other)) for other in self.seen
        )

    def validate(self, raw, box):
        t = parse_json(raw)
        if (
            not isinstance(t, dict)
            or set(t) != {"request", "expected_calls"}
            or not isinstance(t["request"], str)
            or not t["request"].strip()
            or not t["expected_calls"]
        ):
            raise ValueError("Invalid practice task")
        if self.overlaps(t["request"]):
            raise ValueError("Duplicate or held-out overlap")
        try:
            box.validate(t["expected_calls"])
            box.execute(t["expected_calls"])
        except Exception as e:
            raise ValueError(str(e)) from e
        self.seen.append(grams(t["request"]))
        return {"pass": True, "task": t}


def generate(model, box, seeds, blocked, n, index, trace):
    rng = random.Random(index)
    examples = [
        s for s in seeds if s["expected_calls"] and not blocked.overlaps(s["request"])
    ]
    if not examples:
        raise ValueError("Need non-overlapping seed examples with calls")
    guard = Filter(examples)
    guard.seen.extend(blocked.seen)
    for _ in range(n):
        schema = rng.choice(box.tools)
        target = schema["function"]["name"]
        demos = [
            {k: s[k] for k in ("request", "expected_calls")}
            for s in rng.sample(examples, k=min(2, len(examples)))
        ]
        prompt = (
            f"Write one new self-contained practice request for {target}, with all details and absolute dates. Return only a JSON object like these examples. Do not invoke tools.\n"
            + json.dumps(demos, ensure_ascii=False)
            + "\nAvailable schemas: "
            + json.dumps([schema], ensure_ascii=False)
        )
        chat = [{"role": "user", "content": prompt}]
        event = trace.call(
            "generate",
            chat,
            lambda chat=chat: model.generate(chat, sample=True),
            lambda raw: guard.validate(raw, box),
            model,
        )
        if event["score"]["pass"]:
            yield event["score"]["task"]
