"""Private atomic JSON checkpoints and a portable, offline task dashboard."""

from __future__ import annotations

import html
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def _write(path: Path, data: str) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def dashboard(report: dict[str, Any]) -> str:
    def escape(value: Any) -> str:
        return html.escape(str(value), quote=True)

    rows = []
    categories: dict[str, list[bool]] = {}
    for case in report["cases"]:
        categories.setdefault(case["category"], []).append(case["passed"])
        checks = "".join(
            f"<li><span class='{'ok' if check['passed'] else 'bad'}'>"
            f"{'✓' if check['passed'] else '×'}</span> {escape(check['kind'])}"
            f"<pre>{escape(check['detail'])}</pre></li>" for check in case["checks"]
        )
        events = "".join(
            f"<details><summary>{index}. {escape(event['tool'])}"
            f" <small>{event.get('elapsed_seconds', 0):.2f}s</small></summary>"
            f"<pre>{escape(json.dumps(event['arguments'], ensure_ascii=False, indent=2))}</pre>"
            f"<pre>{escape(event.get('result', 'interrupted before result'))}</pre></details>"
            for index, event in enumerate(case["events"], 1)
        ) or "<p>No tools called.</p>"
        replies = "".join(f"<p>{escape(reply)}</p>" for reply in case["replies"])
        error = f"<pre class='bad'>{escape(case['error'])}</pre>" if case["error"] else ""
        device = (
            "<details><summary>Device fixture · before/after and cleanup</summary><pre>"
            + escape(json.dumps(case["device"], ensure_ascii=False, indent=2)) + "</pre></details>"
        ) if case.get("device") else ""
        label = "BLOCKED" if case["status"] == "blocked" else ("PASS" if case["passed"] else "FAIL")
        rows.append(
            f"<article data-state='{'pass' if case['passed'] else 'fail'}'>"
            f"<header><div><span class='eyebrow'>{escape(case['category'])}</span>"
            f"<h2>{escape(case['id'])}</h2></div>"
            f"<b class='pill {'ok' if case['passed'] else 'bad'}'>{label}</b></header>"
            f"<p class='muted'>{case['elapsed_seconds']:.1f}s · {case['steps']} model steps · "
            f"{case['tool_calls']} tool calls · {case.get('repairs', 0)} repairs · "
            f"{escape(case['status'])}</p>{error}{device}"
            f"<details><summary>Verification · {sum(check['passed'] for check in case['checks'])}"
            f"/{len(case['checks'])}</summary><ul>{checks}</ul></details>"
            f"<details><summary>Assistant replies</summary>{replies}</details>"
            f"<details><summary>Action history</summary>{events}</details>"
            f"<details><summary>Full conversation</summary><pre>"
            f"{escape(json.dumps(case.get('conversations', [case['messages']]), ensure_ascii=False, indent=2))}"
            f"</pre></details></article>"
        )
    category_rows = "".join(
        f"<div class='category'><span>{escape(name)}</span><b>{sum(scores)}/{len(scores)}</b>"
        f"<meter min='0' max='{len(scores)}' value='{sum(scores)}'></meter></div>"
        for name, scores in sorted(categories.items())
    )
    elapsed = sum(case["elapsed_seconds"] for case in report["cases"])
    template = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NUMS · Task Observatory</title>
<style>
:root{color-scheme:dark;--bg:#0b1019;--card:#141e2e;--line:#26344c;--muted:#a2b3ca;--mint:#82e9c0;--bad:#ff9ea8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:#eef4ff;font:16px/1.6 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:48px 24px 80px}.brand{letter-spacing:.2em;color:var(--mint);font-size:12px;font-weight:700}
h1{font-size:clamp(32px,5vw,56px);line-height:1.15;margin:18px 0}h2{margin:4px 0;font-size:22px}
.muted,small,.eyebrow{color:var(--muted)}.eyebrow{text-transform:uppercase;font-size:11px;letter-spacing:.15em}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin:32px 0}
.stat,article,aside{border:1px solid var(--line);border-radius:18px;background:var(--card);padding:24px}
.stat b{display:block;font-size:32px;line-height:1.3}.stat span{color:var(--muted);font-size:13px}
.layout{display:grid;grid-template-columns:240px 1fr;gap:24px;align-items:start}aside{position:sticky;top:20px;padding:20px}
article{margin-bottom:18px}header{display:flex;justify-content:space-between;gap:12px;align-items:center}
.pill{border:1px solid currentColor;border-radius:20px;padding:4px 12px;font-size:12px;letter-spacing:.1em}
.ok{color:var(--mint)}.bad{color:var(--bad)}details{border-top:1px solid var(--line);padding:12px 0}
summary{cursor:pointer;font-weight:600}details details{margin:8px 0 0 14px}pre{white-space:pre-wrap;overflow-wrap:anywhere;
background:#0b1422;border-radius:10px;padding:14px;font:12px/1.6 ui-monospace,monospace;max-height:380px;overflow:auto}
ul{padding-left:20px}li{margin:10px 0}.category{margin:18px 0}.category b{float:right}meter{display:block;width:100%;height:10px;margin-top:8px}
button{background:#202f48;color:#eef4ff;border:1px solid #465978;border-radius:8px;padding:8px 12px;cursor:pointer}
button[aria-pressed=true]{border-color:var(--mint);color:var(--mint)}.filters{display:flex;gap:8px;margin-bottom:18px;flex-wrap:wrap}
a{color:var(--mint)}footer{font-size:12px;color:var(--muted);margin-top:30px;overflow-wrap:anywhere}
@media(max-width:760px){main{padding:28px 16px}.stats{grid-template-columns:repeat(2,1fr)}.layout{grid-template-columns:1fr}aside{position:static}}
</style></head><body><main><div class="brand">NUMS / TASK OBSERVATORY</div>
<h1>Proof of work.</h1><p class="muted">__SUITE__ · __MODEL__ · __STATUS__</p>
<p>Real tool actions. Checked outcomes. Every failure visible.</p>
<div class="stats"><div class="stat"><b>__PASSED__/__TOTAL__</b><span>Tasks verified</span></div>
<div class="stat"><b>__ACCURACY__%</b><span>Suite success</span></div>
<div class="stat"><b>__ELAPSED__s</b><span>Measured case time</span></div>
<div class="stat"><b>__COMPLETED__/__TOTAL__</b><span>Tasks completed</span></div></div>
<div class="layout"><aside><h2>Coverage</h2>__CATEGORIES__
<p class="muted">Fixture tasks measure this suite only. They do not establish universal capability.</p>
<a href="report.json">Open raw JSON ↗</a></aside><section aria-label="Task results">
<div class="filters"><button aria-pressed="true" data-filter="all">All tasks</button>
<button aria-pressed="false" data-filter="fail">Failures</button>
<button aria-pressed="false" data-filter="pass">Passed</button></div>__ROWS__</section></div>
<footer>__STARTED__<br>Suite SHA-256: __DIGEST__<br>Python execution: __CODE__ · Reports contain task content; keep them private.</footer>
</main><script>
document.querySelectorAll('button[data-filter]').forEach(button=>button.addEventListener('click',()=>{
document.querySelectorAll('button[data-filter]').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
document.querySelectorAll('article').forEach(a=>{a.hidden=button.dataset.filter!=='all'&&a.dataset.state!==button.dataset.filter;});
}));
</script></body></html>"""
    replacements = {
        "SUITE": escape(report["suite"]), "MODEL": escape(report["model"]),
        "STATUS": escape(report["status"]), "PASSED": str(report["passed"]),
        "TOTAL": str(report["total"]), "COMPLETED": str(report["completed"]),
        "ACCURACY": f"{report['accuracy'] * 100:.0f}", "ELAPSED": f"{elapsed:.1f}",
        "ROWS": "".join(rows), "CATEGORIES": category_rows,
        "STARTED": escape(report["started_at"]), "DIGEST": escape(report["suite_digest"]),
        "CODE": "enabled" if report["allow_code"] else "disabled",
    }
    # One substitution pass prevents task text from being interpreted as a template.
    import re
    return re.sub(r"__([A-Z]+)__", lambda match: replacements[match.group(1)], template)


def save_report(output: Path, report: dict[str, Any]) -> None:
    _write(output / "report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    _write(output / "index.html", dashboard(report))
