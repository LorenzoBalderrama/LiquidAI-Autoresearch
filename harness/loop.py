import argparse
import gc
import hashlib
import re
import shutil
import time
import uuid
from pathlib import Path

import yaml

from evals.report_card import report
from evals.sandbox_eval import CASES, evaluate
from harness.attempt import attempt
from harness.eval_gate import keep
from harness.generate_tasks import Filter, generate
from harness.model import check_mlx, model, offline
from harness.registry import Registry
from harness.sandbox import Sandbox, catalog, rows
from harness.tracking import Trace
from harness.train_lora import train


def run(cfg, run_id, root=Path("."), experimental=False):
    offline()
    cfg = cfg.copy()
    cfg.pop("tracking", None)  # Ignore the retired option in older configs.
    cfg.setdefault("seeds", str(Path(cfg["heldout"]).with_name("seeds.jsonl")))
    if not re.fullmatch(r"[\w-]+", run_id):
        raise ValueError("Invalid run ID")
    infer, trainer = cfg["backend"]["inference"], cfg["backend"]["training"]
    if "mlx" in (infer, trainer):
        if not experimental or (infer, trainer) != ("mlx", "mlx"):
            raise ValueError("Set both backends to mlx and pass --experimental")
        check_mlx()
    elif (infer, trainer) not in {
        ("transformers", "trl"),
        ("llamacpp", "trl"),
        ("fake", "noop"),
    }:
        raise ValueError("Incompatible backend combination")
    opts = cfg["loop"]
    gate = cfg["gate"]
    if (
        gate["metric"] != "task_completion"
        or min(gate["min_gain"], gate["max_regression"]) < 0
    ):
        raise ValueError("Invalid gate config")
    folder = root / "reports" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    registry = Registry(root / "adapters" / run_id)
    s = registry.state
    fingerprint = {
        k: hashlib.sha256(Path(cfg[k]).read_bytes()).hexdigest()
        for k in ("tools", "sandbox", "checks", "heldout", "seeds")
    }
    if "config" in s:
        prev = s["config"]
        prev.pop("tracking", None)
        for k in ("max_rounds", "time_limit_hours", "patience"):
            prev["loop"][k] = opts[k]
        if prev != cfg or s["fingerprint"] != fingerprint:
            raise ValueError("Config or data changed. Start a separate run.")
    s.update(config=cfg, fingerprint=fingerprint)
    if not s["rounds"]:
        registry.save()
    tools, practice, seeds = catalog(cfg)
    heldout = rows(cfg["heldout"])
    if not heldout or (cfg["app"] == "phone-assistant" and len(heldout) != 300):
        raise ValueError("Invalid held-out set")
    validation = Sandbox(cfg, tools)
    for t in heldout:
        validation.validate(t["expected_calls"])
    box = Sandbox(cfg, practice)
    history = s["rounds"]
    start = time.monotonic()
    previous = s["elapsed"]

    def elapsed():
        return previous + time.monotonic() - start

    while not history or (
        len(history) <= opts["max_rounds"]
        and s["stale"] < opts["patience"]
        and elapsed() < opts["time_limit_hours"] * 3600
    ):
        i = len(history)
        print(f"{run_id} · round {i}", flush=True)
        trace = Trace(folder, i)
        candidate = None
        wins = []
        if i:
            parent = registry.best()
            current = model(cfg, parent, (i - 1) * opts["tasks_per_round"])
            guard = Filter(
                heldout + s["seen"] + [{"request": c["prompt"]} for c in CASES]
            )
            for task in generate(
                current, box, seeds, guard, opts["tasks_per_round"], i, trace
            ):
                s["seen"].append({"request": task["request"]})
                event = attempt(current, box, task, trace)
                if event["score"]["task_completion"]:
                    wins.append(task)
            del current
            gc.collect()
            if wins:
                candidate = registry.folder / f"v{i}-{uuid.uuid4().hex[:8]}"
                train(cfg, parent, candidate, wins + s["replay"], practice)
                gc.collect()
        challenger = model(
            cfg, candidate if candidate else registry.best() if i else None
        )
        metrics, failures = evaluate(challenger, cfg, tools, heldout, trace)
        del challenger
        gc.collect()
        accepted = (
            not i
            or bool(wins)
            and keep(
                metrics, history[s["best"]]["metrics"], history[0]["metrics"], gate
            )
        )
        if candidate and not accepted:
            shutil.rmtree(candidate)
        s["elapsed"] = elapsed()
        registry.register(metrics, failures, candidate, accepted, wins)
        report(folder, s)
        print(
            f"{len(wins)} wins · completion {metrics['task_completion']:.2%} · best {s['best']}",
            flush=True,
        )
    report(folder, s)
    print(folder / "report.html")
    return registry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="tools.yaml")
    parser.add_argument("--run-id", default=time.strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--max-rounds", type=int)
    parser.add_argument("--tasks-per-round", type=int)
    parser.add_argument("--experimental", action="store_true")
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    for k in ("max_rounds", "tasks_per_round"):
        if getattr(args, k) is not None:
            cfg["loop"][k] = getattr(args, k)
    if args.fake:
        cfg["backend"] = {"inference": "fake", "training": "noop"}
    run(cfg, args.run_id, experimental=args.experimental)


if __name__ == "__main__":
    main()
