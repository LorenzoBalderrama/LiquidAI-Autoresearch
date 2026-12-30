import html
import json
import platform


def report(folder, state):
    history = state["rounds"]
    base = history[0]["metrics"]
    champion = history[state["best"]]
    best = champion["metrics"]
    gate = state["config"]["gate"]
    threshold = f"Keep when completion gain exceeds {gate['min_gain']:.2%} and regression drop stays within {gate['max_regression']:.2%} of base."
    title = f"{state['config']['app']} · round {state['best']} selected"
    if state["config"]["backend"]["inference"] == "fake":
        title += " · TEST FIXTURE"
    machine = f"{platform.system()} {platform.machine()} · peak process RSS (GB)"
    table = [(k, f"{v:.4f}", f"{best[k]:.4f}") for k, v in base.items()]
    delta = f"Regression change vs base {best['regression'] - base['regression']:+.2%}"
    md = [
        f"# {title}",
        machine,
        threshold,
        "|Metric|Base|Best|\n|---|---:|---:|\n"
        + "\n".join("|" + "|".join(row) + "|" for row in table),
        delta,
        "## Held-out task completion",
    ]
    h = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
        <meta name="viewport" content="width=device-width,initial-scale=1">
        <title>Overnight evaluation</title>
        <style>
        body{max-width:860px;margin:4vh auto;padding:1rem;font:16px/1.5 system-ui;color:#183149;background:#f7faf9}
        header{background:#123740;color:white;border-radius:16px;padding:1.4rem}
        small{letter-spacing:.13em;color:#93e3d3}h1{font-size:clamp(20px,4vw,32px);margin:.25em 0}
        h2{font-size:20px;margin-top:2em}table{width:100%;border-collapse:collapse;background:white}
        th,td{padding:.5em;text-align:right;border-bottom:1px solid #d9e2e4;font-variant-numeric:tabular-nums}
        th{background:#e7f1f0}td:first-child,th:first-child{text-align:left;overflow-wrap:anywhere}
        pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#edf1f4;padding:1rem}
        b{display:block;height:12px;border-radius:8px}
        .track{background:#e2eaeb;border-radius:8px}.round{margin:.8em 0;font-variant-numeric:tabular-nums}
        @media(max-width:500px){body{font-size:14px}td,th{padding:.3em}}
        </style><body>""",
        f"<header><small>OVERNIGHT EVALUATION · {html.escape(folder.name)}</small><h1>{html.escape(title)}</h1>{delta}</header>",
        f"<p>{html.escape(machine)}</p><table><tr><th>Metric<th>Base<th>Best</tr>",
    ]
    h.extend("<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>" for row in table)
    h.extend(["</table>", "<h2>Held-out task completion</h2>", threshold])
    chart = []
    for r in history:
        score = r["metrics"]["task_completion"]
        label = (
            "base"
            if not r["index"]
            else "kept"
            if r["kept"]
            else "discarded"
            if r["wins"]
            else "no wins"
        )
        caption = f"{r['index']:02} {score:6.1%} {label}"
        count = "1 win" if r["wins"] == 1 else f"{r['wins']} wins"
        detail = f"{count} · regression {r['metrics']['regression'] - base['regression']:+.2%}"
        chart.append(f"{caption:20} {detail} " + "█" * round(score * 32))
        color = "#007867" if r["kept"] else "#bf562a"
        h.append(
            f'<div class="round">{caption} · {detail}<div class="track"><b style="background:{color};width:{score:.2%}"></b></div></div>'
        )
    md.append("```text\n" + "\n".join(chart) + "\n```")
    md.append("## Top 10 failures on selected model")
    h.append("<h2>Top 10 failures on selected model</h2>")
    if not champion["failures"]:
        md.append("No held-out failures.")
        h.append("<p>No held-out failures.</p>")
    for case in champion["failures"]:
        raw = json.dumps(case, ensure_ascii=False, indent=2)
        md.append("    " + raw.replace("\n", "\n    "))
        h.append("<pre>" + html.escape(raw) + "</pre>")
    h.append("</body></html>")
    (folder / "report.md").write_text("\n\n".join(md) + "\n")
    (folder / "report.html").write_text("\n".join(h))
