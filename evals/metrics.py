import resource
import sys


def metrics(events):
    n = len(events)
    scores = [e["score"] for e in events]
    result = {
        k: sum(s[k] for s in scores) / n
        for k in (
            "tool_selection_acc",
            "exec_success",
            "task_completion",
            "json_validity",
        )
    }
    total = sum(s["total"] for s in scores)
    elapsed = sum(e["seconds"] for e in events)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result.update(
        argument_acc=sum(s["hits"] for s in scores) / total
        if total
        else result["task_completion"],
        latency_ms=1000 * elapsed / n,
        tokens_per_sec=sum(e["tokens"] for e in events) / max(elapsed, 1e-9),
        peak_memory_gb=peak * (1 if sys.platform == "darwin" else 1024) / 1e9,
    )
    return result
