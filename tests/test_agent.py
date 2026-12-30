import json
from pathlib import Path

import pytest
import yaml

from harness.eval_gate import keep
from harness.generate_tasks import Filter
from harness.loop import run
from harness.model import parse_calls
from harness.registry import Registry
from harness.sandbox import Sandbox, catalog, rows
from harness.verify import matches, verify


@pytest.fixture
def cfg():
    cfg = yaml.safe_load(Path("tools.yaml").read_text())
    cfg["backend"] = {"inference": "fake", "training": "noop"}
    cfg["loop"].update(max_rounds=2, tasks_per_round=3)
    return cfg


@pytest.mark.parametrize(
    "rule,a,b,bad",
    [
        ("exact", "ABC", "ABC", "abc"),
        ("date", "2028-02-29", "2028-02-29", "Feb 29"),
        ("number", 3, 3.0, "3"),
        ("name", "José Lee", " JOSÉ   lee ", "José"),
        ("text", "Pay ten", "pay TEN", "Don't pay ten"),
        ("number", 1, 1, True),
        ("time", "09:00", "9:00", "9am"),
        ("datetime", "2026-01-02T12:00", "2026-01-02T12:00:00", "2026-01-02"),
        ("list_name", ["Sam", "Jay"], ["jay", "Sam"], ["Jay", "Jay"]),
        ("expr", "3*4", "12", "open('file')"),
        ("code", "a-23", "A23", "A32"),
        ("enum", "on", " ON ", "yes"),
        ("bool", True, True, 1),
    ],
)
def test_rules(rule, a, b, bad):
    assert matches(rule, a, b)
    assert not matches(rule, a, bad)


def test_calendar():
    assert not matches("date", "2027-02-29", "2027-02-29")


def test_gate(cfg):
    base = {"task_completion": 0.4, "regression": 0.8}
    gate = dict(cfg["gate"], min_gain=0.1)
    assert keep({"task_completion": 0.51, "regression": 0.78}, base, base, gate)
    for completion, regression in [(0.3, 0.9), (0.5, 0.8), (0.6, 0.77)]:
        assert not keep(
            {"task_completion": completion, "regression": regression}, base, base, gate
        )


def test_overlap(cfg):
    block = Filter(rows(cfg["heldout"]))
    assert block.overlaps("CAN you switch off the lights, please?")
    assert not block.overlaps("Leave Mark a note")


def test_verify(cfg):
    tools, _, seeds = catalog(cfg)
    box = Sandbox(cfg, tools)
    gold = seeds[0]["expected_calls"]
    assert verify(box, gold, gold)["task_completion"]
    for patch in [{"seats": 1}, {"room": "Map"}, {"seats": True}, {"foo": 1}]:
        pred = [dict(gold[0], arguments=dict(gold[0]["arguments"], **patch))]
        assert not verify(box, gold, pred)["task_completion"]
    impossible = [dict(gold[0], arguments=dict(gold[0]["arguments"], seats=30))]
    assert not verify(box, impossible, impossible)["exec_success"]
    assert not verify(box, gold, gold + gold)["task_completion"]
    assert not verify(box, [], None)["task_completion"]
    assert verify(box, [], [])["task_completion"]


def test_sandbox(cfg, tmp_path):
    path = tmp_path / "mock.py"
    path.write_text(
        "state=[]\ndef book_room(**kw): state.append(1);return len(state)\ndef leave_note(**kw):return len(state)"
    )
    tools, _, seeds = catalog(cfg)
    train, evaluation = [Sandbox(dict(cfg, sandbox=str(path)), tools) for _ in range(2)]
    assert train.execute(seeds[0]["expected_calls"] * 2) == [1, 2]
    assert evaluation.execute(seeds[1]["expected_calls"]) == [0]


def test_template(cfg):
    tools, _, seeds = catalog(cfg)
    raw = """<tool_call>
<function=book_room>
<parameter=room>
Maple
</parameter>
<parameter=date>
2027-04-21
</parameter>
<parameter=seats>
4
</parameter>
</function>
</tool_call>"""
    assert parse_calls(raw, tools) == seeds[0]["expected_calls"]
    for s in [raw + " sorry", raw[:-1], "", '[{"name":1,"name":2}]']:
        with pytest.raises(ValueError):
            parse_calls(s, tools)


def test_registry(tmp_path, cfg):
    reg = Registry(tmp_path)
    reg.state["config"] = cfg
    reg.register({}, [], None, True, [])
    path = tmp_path / "v1"
    path.mkdir()
    reg.register({}, [], path, True, [])
    reg.register({}, [], None, False, [])
    assert reg.restore(0) is None
    assert Registry(tmp_path).restore() == path
    with pytest.raises(ValueError):
        reg.restore(2)


def test_rounds(tmp_path, cfg):
    reg = run(cfg, "test", tmp_path)
    s = reg.state
    assert len(s["rounds"]) == 3
    assert all(r["wins"] for r in s["rounds"][1:])
    assert s["best"] == 0 and s["stale"] == 2
    assert not list(reg.folder.glob("v*"))
    folder = tmp_path / "reports/test"
    for ext in ("html", "md"):
        assert "discarded" in (folder / f"report.{ext}").read_text()
    for i in range(3):
        events = list(
            map(json.loads, (folder / f"round-{i}.jsonl").read_text().splitlines())
        )
        assert len([e for e in events if e["phase"] == "heldout"]) == 3
        assert len([e for e in events if e["phase"] == "regression"]) == 8
    assert not {t["request"] for t in rows(cfg["heldout"])} & {
        t["request"] for t in s["replay"]
    }
    # Runs saved before local-only logging must still resume.
    s["config"]["tracking"] = "none"
    reg.save()
    cfg["loop"].update(max_rounds=5, patience=3)
    assert len(run(cfg, "test", tmp_path).state["rounds"]) == 4
    with pytest.raises(ValueError):
        run(dict(cfg, model="other"), "test", tmp_path)


def test_execution_alone_is_not_a_win(cfg):
    tools, _, seeds = catalog(cfg)
    box = Sandbox(cfg, tools)
    result = verify(box, seeds[0]["expected_calls"], seeds[1]["expected_calls"])
    assert result["json_validity"] and result["exec_success"]
    assert not result["tool_selection_acc"] and not result["task_completion"]
    gold = seeds[0]["expected_calls"] + seeds[1]["expected_calls"]
    assert not verify(box, gold, gold[::-1])["task_completion"]
    box.phone = True
    assert verify(box, gold, gold[::-1])["task_completion"]


def test_generation_filter(cfg):
    tools, _, seeds = catalog(cfg)
    box = Sandbox(cfg, tools)
    heldout = rows(cfg["heldout"])
    guard = Filter(heldout)
    near = dict(heldout[0], request=heldout[0]["request"] + " Please!")
    for item in [
        near,
        heldout[0],
        dict(seeds[0], expected_calls=[]),
        dict(seeds[0], expected_calls=[{"name": "unknown", "arguments": {}}]),
    ]:
        with pytest.raises(ValueError):
            guard.validate(json.dumps(item), box)
    raw = json.dumps(seeds[0])
    assert guard.validate(raw, box)["pass"]
    with pytest.raises(ValueError):
        guard.validate(raw, box)


def test_replay_reaches_only_trainer(cfg, tmp_path, monkeypatch):
    from harness import loop
    from harness.train_lora import train

    batches = []

    def capture(config, parent, dest, tasks, tools):
        batches.append(tasks)
        return train(config, parent, dest, tasks, tools)

    monkeypatch.setattr(loop, "train", capture)
    cfg["loop"]["replay_size"] = 1
    reg = loop.run(cfg, "replay", tmp_path)
    assert len(batches) == 2
    assert batches[1][-1] == batches[0][-1]
    assert len(batches[1]) == reg.state["rounds"][2]["wins"] + 1
    protected = Filter(rows(cfg["heldout"]))
    assert not any(protected.overlaps(t["request"]) for batch in batches for t in batch)


def test_no_wins_still_runs_eval(cfg, tmp_path):
    cfg["loop"].update(tasks_per_round=0, patience=1)
    state = run(cfg, "empty", tmp_path).state
    assert len(state["rounds"]) == 2 and not state["replay"]
    events = list(
        map(
            json.loads,
            (tmp_path / "reports/empty/round-1.jsonl").read_text().splitlines(),
        )
    )
    assert sum(e["phase"] == "heldout" for e in events) == 3


def test_experimental_is_opt_in(cfg, tmp_path):
    cfg["backend"] = {"inference": "mlx", "training": "mlx"}
    with pytest.raises(ValueError, match="experimental"):
        run(cfg, "mlx", tmp_path)
