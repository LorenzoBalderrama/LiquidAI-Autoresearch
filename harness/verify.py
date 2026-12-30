import ast
import math
import operator
import re
import unicodedata
from datetime import date, datetime, time
from difflib import SequenceMatcher

from jsonschema import ValidationError


def normalize(s):
    s = unicodedata.normalize("NFKD", s.casefold())
    return " ".join(
        "".join(
            " " if unicodedata.category(c)[0] in "PSZ" else c
            for c in s
            if unicodedata.category(c) != "Mn"
        ).split()
    )


def arithmetic(s):
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Mod: operator.mod,
        ast.Pow: math.pow,
    }

    def value(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return (-1 if isinstance(n.op, ast.USub) else 1) * value(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](value(n.left), value(n.right))
        raise ValueError

    if len(s) > 128:
        raise ValueError
    result = value(
        ast.parse(
            s.replace("^", "**").replace("×", "*").replace("÷", "/"), mode="eval"
        ).body
    )
    if not math.isfinite(result):
        raise ValueError
    return result


def pair(left, right, score):
    """Maximum weight alignment for small unordered call sets."""
    from functools import lru_cache

    @lru_cache(None)
    def best(i, used):
        if i == len(left):
            return 0, ()
        choices = [(-1, 0)] + [
            (j, score(left[i], v)) for j, v in enumerate(right) if not used >> j & 1
        ]
        options = []
        for j, w in choices:
            total, rest = best(i + 1, used if j < 0 else used | 1 << j)
            options.append((total + w, (j, *rest)))
        return max(options)

    return best(0, 0)[1]


def matches(rule, a, b, phone=False):
    try:
        if rule in ("number", "int"):
            return (
                type(a) in (float, int)
                and type(b) in (float, int)
                and abs(a - b) < 1e-6
            )
        if type(a) is not type(b):
            return False
        if rule in ("exact", "bool"):
            return a == b
        if rule.startswith("list_"):
            if not isinstance(a, list) or len(a) != len(b):
                return False
            # Multiset equality, including duplicate values.
            remaining = b.copy()
            for x in a:
                idx = next(
                    (
                        i
                        for i, y in enumerate(remaining)
                        if matches(rule[5:], x, y, phone)
                    ),
                    None,
                )
                if idx is None:
                    return False
                remaining.pop(idx)
            return True
        if not isinstance(a, str):
            return False
        if rule in ("date", "datetime", "time"):
            pattern = {
                "date": r"\d{4}-\d\d-\d\d",
                "time": r"\d{1,2}:\d\d(:\d\d)?",
                "datetime": r"\d{4}-\d\d-\d\dT\d\d:\d\d(:\d\d)?",
            }[rule]

            def parse(s):
                if not re.fullmatch(pattern, s):
                    raise ValueError
                return {"date": date, "datetime": datetime, "time": time}[
                    rule
                ].fromisoformat("0" + s if s[1] == ":" else s)

            return parse(a) == parse(b)
        if rule in ("name", "text"):
            if not phone:
                return " ".join(a.casefold().split()) == " ".join(b.casefold().split())
            x, y = sorted((normalize(a), normalize(b)), key=len)
            return (
                x == y
                or bool(x)
                and (
                    (x in y and len(x) * 2 >= len(y))
                    or (rule == "text" and SequenceMatcher(None, x, y).ratio() >= 0.6)
                )
            )
        if rule == "code":
            return re.sub(r"[\s().-]", "", a.casefold()) == re.sub(
                r"[\s().-]", "", b.casefold()
            )
        if rule == "enum":
            return a == b.strip().lower()
        if rule == "expr":
            return math.isclose(arithmetic(a), arithmetic(b), abs_tol=1e-9)
    except (ArithmeticError, ValueError, SyntaxError, TypeError):
        return False
    return False


def canonical(box, c):
    args = c["arguments"].copy()
    if box.phone:
        schema = box.schemas[c["name"]].schema
        args = {
            k: v
            for k, v in args.items()
            if k in schema.get("required", []) or v not in ("", None, [])
        }
        for k, p in schema.get("properties", {}).items():
            if "default" in p:
                args.setdefault(k, p["default"])
        if args.get("end_date") == args.get("date"):
            args.pop("end_date", None)
    return args


def verify(box, gold, calls):
    result = {
        "json_validity": False,
        "exec_success": False,
        "tool_selection_acc": False,
        "task_completion": False,
        "hits": 0,
        "total": sum(len(c["arguments"]) for c in gold),
    }
    try:
        box.validate(calls)
        result["json_validity"] = True
        try:
            box.execute(calls)
            result["exec_success"] = True
        except Exception as e:  # noqa: BLE001 - a mock may raise any application error
            result["error"] = str(e)

        def compare(g, p):
            a, b = canonical(box, g), canonical(box, p)
            hits = (
                sum(
                    matches(box.checks[g["name"]][k], a[k], b[k], box.phone)
                    for k in a.keys() & b.keys()
                )
                if g["name"] == p["name"]
                else 0
            )
            return hits, len(a.keys() | b.keys())

        def weight(g, p):
            if g["name"] != p["name"]:
                return -1
            h, n = compare(g, p)
            return 100000 + 1000 * (h == n) + h

        if box.phone and max(len(gold), len(calls)) <= 10:
            order = pair(gold, calls, weight)
        else:
            order = tuple(i if i < len(calls) else -1 for i in range(len(gold)))
        selected = len(gold) == len(calls)
        total = hits = 0
        for g, j in zip(gold, order):
            if j < 0:
                selected = False
                total += len(canonical(box, g))
                continue
            selected &= g["name"] == calls[j]["name"]
            h, n = compare(g, calls[j])
            hits += h
            total += n
        total += sum(
            len(canonical(box, p)) for j, p in enumerate(calls) if j not in order
        )
        result.update(
            hits=hits,
            total=total,
            tool_selection_acc=selected,
            task_completion=selected and hits == total and result["exec_success"],
        )
    except (ValidationError, KeyError, TypeError, ValueError, RecursionError) as e:
        result["error"] = str(e)
    return result
