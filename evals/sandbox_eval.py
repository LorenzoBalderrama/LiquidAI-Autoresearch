import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from evals.metrics import metrics
from harness.attempt import attempt
from harness.model import parse_json
from harness.sandbox import Sandbox, execute_mocks

CASES = json.loads(
    Path(__file__).with_name("regression").joinpath("cases.json").read_text()
)


class EvalSandbox(Sandbox):
    def __init__(self, cfg, tools, pool):
        super().__init__(cfg, tools)
        self.pool = pool

    def execute(self, calls):
        return self.pool.submit(execute_mocks, self.path, calls).result()


def evaluate(model, cfg, tools, heldout, trace):
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        return score(model, EvalSandbox(cfg, tools, pool), heldout, trace)


def score(model, box, heldout, trace):
    events = []
    failures = []
    for task in heldout:
        event = attempt(model, box, task, trace, "heldout")
        events.append(event)
        if not event["score"]["task_completion"]:
            failures.append(
                {
                    "request": task["request"],
                    "expected": task["expected_calls"],
                    "output": event["output"],
                    "score": event["score"],
                }
            )
    result = metrics(events)
    groups = {"instructions": [], "structured": []}
    for case in CASES:
        chat = [{"role": "user", "content": case["prompt"]}]

        def judge(raw, expected=case["answer"]):
            return {
                "pass": json.dumps(parse_json(raw), sort_keys=True)
                == json.dumps(expected, sort_keys=True)
            }

        event = trace.call(
            "regression",
            chat,
            lambda chat=chat: model.generate(chat),
            judge,
            model,
            expected=case["answer"],
        )
        groups[case["group"]].append(event["score"]["pass"])
    result.update({k: mean(v) for k, v in groups.items()})
    result["regression"] = mean(result[k] for k in groups)
    failures.sort(
        key=lambda x: (
            x["score"]["json_validity"],
            x["score"]["exec_success"],
            x["score"]["tool_selection_acc"],
        )
    )
    return result, failures[:10]
