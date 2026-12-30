from decimal import Decimal


def keep(candidate, best, base, gate):
    def d(x):
        return Decimal(str(x))

    return d(candidate["task_completion"]) - d(best["task_completion"]) > d(
        gate["min_gain"]
    ) and d(base["regression"]) - d(candidate["regression"]) <= d(
        gate["max_regression"]
    )
