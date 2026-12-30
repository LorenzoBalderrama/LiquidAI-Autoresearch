"""Side-by-side terminal demo. No mock or real tools are invoked."""

import argparse
import json
import textwrap
from pathlib import Path

from harness.model import model, parse_calls
from harness.registry import Registry
from harness.sandbox import catalog


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--version", type=int)
    args = p.parse_args()
    reg = Registry(Path("adapters") / args.run)
    if args.version is not None:
        reg.restore(args.version)
    s = reg.state
    cfg = s["config"]
    tools, _, _ = catalog(cfg)
    base = model(cfg)
    path = reg.version(s["active"])
    selected = model(cfg, path) if path else base
    print(
        "Base".ljust(54),
        f"Round {s['active']}" if path else "Base retained (no adapter active)",
    )

    def response(net, prompt):
        raw = net.tool_call(prompt, tools)
        try:
            return json.dumps(parse_calls(raw, tools), ensure_ascii=False)
        except (ValueError, KeyError, TypeError):
            return "Invalid output: " + repr(raw)

    while True:
        try:
            prompt = input("> ").strip()
        except EOFError:
            return
        if not prompt:
            return
        a = response(base, prompt)
        b = response(selected, prompt) if path else a
        from itertools import zip_longest

        for left, right in zip_longest(
            textwrap.wrap(a, 52), textwrap.wrap(b, 52), fillvalue=""
        ):
            print(left.ljust(54), right)


if __name__ == "__main__":
    main()
