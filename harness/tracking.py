import json
from time import perf_counter


class Trace:
    def __init__(self, folder, index):
        self.path = folder / f"round-{index}.jsonl"

    def call(self, phase, inputs, fn, judge, model, expected=None):
        start = perf_counter()
        try:
            raw = fn()
        except Exception as exc:
            self.write(
                {
                    "phase": phase,
                    "input": inputs,
                    "output": None,
                    "score": {"error": str(exc)},
                    "seconds": perf_counter() - start,
                }
            )
            raise
        seconds = perf_counter() - start
        try:
            score = judge(raw)
        except (ValueError, KeyError, TypeError, RecursionError) as e:
            score = {"error": str(e), "pass": False}
        event = {
            "phase": phase,
            "expected": expected,
            "input": inputs,
            "output": raw,
            "score": score,
            "seconds": seconds,
            "tokens": model.tokens,
        }
        self.write(event)
        return event

    def write(self, event):
        with self.path.open("a") as f:
            print(json.dumps(event, ensure_ascii=False), file=f)
