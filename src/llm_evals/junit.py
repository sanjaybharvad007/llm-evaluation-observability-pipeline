"""JUnit XML parsing, shared by the triage task (as model input) and by build-health ingestion."""

from __future__ import annotations

from typing import Any

from defusedxml import ElementTree


def parse_junit(xml_text: str) -> dict[str, Any]:
    """Summarise a JUnit XML report. Parsed with defusedxml: CI artifacts are untrusted input."""
    root = ElementTree.fromstring(xml_text)
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    tests: list[dict[str, Any]] = []
    for suite in suites:
        for case in suite.iter("testcase"):
            status, message, detail = "passed", None, None
            for child in case:
                if child.tag in ("failure", "error"):
                    status = "failed" if child.tag == "failure" else "error"
                    message = child.get("message")
                    detail = (child.text or "").strip()[-2000:] or None
                elif child.tag == "skipped":
                    status = "skipped"
            tests.append(
                {
                    "suite": case.get("classname") or suite.get("name") or "",
                    "name": case.get("name") or "",
                    "status": status,
                    "duration_s": float(case.get("time") or 0),
                    "message": message,
                    "detail": detail,
                }
            )
    counts = {s: sum(t["status"] == s for t in tests) for s in ("passed", "failed", "error", "skipped")}
    return {"total": len(tests), **counts, "tests": tests}


def render_test_report(xml_text: str | None) -> str:
    """A compact, model-readable summary of a JUnit report (failures with their messages)."""
    if not xml_text:
        return "(no JUnit report was uploaded for this run)"
    report = parse_junit(xml_text)
    lines = [
        f"{report['total']} tests: {report['passed']} passed, {report['failed']} failed, "
        f"{report['error']} errors, {report['skipped']} skipped"
    ]
    for test in report["tests"]:
        if test["status"] in ("failed", "error"):
            lines.append(f"- {test['suite']}::{test['name']} [{test['status']}]: {test['message'] or ''}")
            if test.get("detail"):
                lines.append("    " + test["detail"][-600:].replace("\n", "\n    "))
    return "\n".join(lines)
