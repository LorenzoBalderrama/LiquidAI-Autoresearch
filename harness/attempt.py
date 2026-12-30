from harness.model import messages, parse_calls
from harness.verify import verify


def attempt(model, box, task, trace, phase="practice"):
    request, context = task["request"], task.get("context")

    def judge(raw):
        try:
            calls = parse_calls(raw, box.tools)
        except (ValueError, TypeError, KeyError, RecursionError) as e:
            return dict(verify(box, task["expected_calls"], None), error=str(e))
        return verify(box, task["expected_calls"], calls)

    return trace.call(
        phase,
        {"messages": messages(request, context), "tools": box.tools},
        lambda: model.tool_call(request, box.tools, context),
        judge,
        model,
        expected=task["expected_calls"],
    )
