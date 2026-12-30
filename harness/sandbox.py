"""Only trusted, local mock modules belong here. No model-generated source."""

import json
import runpy
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator, FormatChecker


def rows(path):
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return [
            {
                "request": r["request"],
                "context": r["context"],
                "expected_calls": json.loads(r["calls"]),
            }
            for r in pq.read_table(path).to_pylist()
        ]
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def catalog(config):
    tools = json.loads(Path(config["tools"]).read_text())
    seeds = rows(config["seeds"])
    if config["app"] == "phone-assistant":
        seen = {c["name"] for t in seeds for c in t["expected_calls"]}
        practice = [t for t in tools if t["function"]["name"] in seen]
        if (len(tools), len(practice)) != (108, 98):
            raise ValueError("Unexpected phone split")
    else:
        practice = tools
    return tools, practice, seeds


class Sandbox:
    def __init__(self, cfg, tools):
        self.tools = tools
        self.phone = cfg["app"] == "phone-assistant"
        self.checks = yaml.safe_load(Path(cfg["checks"]).read_text())
        self.path = cfg["sandbox"]
        self.schemas = {}
        mocks = runpy.run_path(self.path)
        for spec in tools:
            f = spec["function"]
            if not callable(mocks.get(f["name"])):
                raise TypeError(f"Missing mock for {f['name']}")
            schema = dict(f["parameters"], additionalProperties=False)
            Draft202012Validator.check_schema(schema)
            self.schemas[f["name"]] = Draft202012Validator(
                schema, format_checker=FormatChecker()
            )
            if schema.get("properties", {}).keys() - self.checks[f["name"]].keys():
                raise ValueError(f"Missing rules for {f['name']}")
        if len(self.schemas) != len(tools):
            raise ValueError("Duplicate tool name")

    def validate(self, calls):
        if not isinstance(calls, list):
            raise TypeError("Expected call list")
        for c in calls:
            if (
                not isinstance(c, dict)
                or set(c) != {"name", "arguments"}
                or not isinstance(c["arguments"], dict)
            ):
                raise ValueError("Malformed call")
            self.schemas[c["name"]].validate(c["arguments"])

    def execute(self, calls):
        return execute_mocks(self.path, calls)


def execute_mocks(path, calls):
    from copy import deepcopy

    # Fresh module globals per request, shared only within a multi-call request.
    mocks = runpy.run_path(path)
    return [mocks[c["name"]](**deepcopy(c["arguments"])) for c in calls]
