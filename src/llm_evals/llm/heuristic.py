"""A deterministic, rule-based "model".

It serves two purposes:

* an **offline baseline** for the eval pipeline: any real model has to beat
  these regexes to justify its cost, and the gap is measured, not assumed;
* a zero-dependency provider so the whole pipeline runs in CI without API keys.

`heuristic-v1` is the tuned rule set. `heuristic-v0` is an intentionally naive
earlier revision, kept so the regression gate has something real to catch.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .base import LLMError, LLMResponse, Message, ToolCall, ToolSpec, Usage, estimate_tokens

ACTIONABLE = {"test_failure", "build_error", "lint", "dependency"}

RECOMMENDATIONS = {
    "test_failure": "Inspect the failing assertion and the code under test; propose a fix with a regression test.",
    "build_error": "Fix the compile/collection error at the reported location.",
    "lint": "Apply the formatter/linter fixes locally and push.",
    "dependency": "Pin or add the missing/conflicting dependency and regenerate the lockfile.",
    "infrastructure": "Retry the job; if it recurs, escalate to the CI platform owners. No code change needed.",
    "flaky_test": "Quarantine the test and open a ticket to remove the nondeterminism. Do not patch product code.",
    "timeout": "Retry once; if it recurs, profile the slow step or raise the job time limit.",
}

# Ordered: first match wins. Order encodes precedence between overlapping symptoms.
RULES_V1: list[tuple[str, str]] = [
    ("flaky_test", r"passed on (re-?run|retry)|\bRERUN\b|\d+ rerun|flaky"),
    (
        "infrastructure",
        r"lost communication with the server|No space left on device|OOMKilled|exit code 137|"
        r"Could not resolve host|TLS handshake timeout|503 Service Unavailable|toomanyrequests|"
        r"Error response from daemon|ECONNRESET|runner has received a shutdown signal",
    ),
    (
        "timeout",
        r"exceeded the maximum execution time|has timed out after|Timeout >\d|The operation was canceled",
    ),
    (
        "dependency",
        r"ModuleNotFoundError|No matching distribution found|ResolutionImpossible|ERESOLVE|"
        r"Could not find a version that satisfies|conflicting dependencies|No module named",
    ),
    (
        "lint",
        r"\bruff\b.*(check|format)|Would reformat|would reformat|\bFound \d+ errors?\b|flake8|eslint|mypy",
    ),
    (
        "build_error",
        r"SyntaxError|IndentationError|ERROR collecting|error TS\d+|compilation failed|"
        r"cannot find symbol|error\[E\d+\]|Interrupted: \d+ errors? during collection",
    ),
    ("test_failure", r"^FAILED |AssertionError|\b\d+ failed\b|^E\s+"),
]

# The naive revision: loose substring checks in a careless order.
RULES_V0: list[tuple[str, str]] = [
    ("timeout", r"(?i)timeout|timed out"),
    ("infrastructure", r"(?i)connection|killed|network"),
    ("build_error", r"(?i)error"),
    ("test_failure", r"(?i)fail"),
]

_FAILED_RE = re.compile(r"^FAILED\s+(\S+::\S+)", re.M)
_PYTEST_FRAME_RE = re.compile(r"^([\w./\\-]+\.py):(\d+): (\w+)", re.M)
_PY_FRAME_RE = re.compile(r'File "([^"]+\.py)", line (\d+)')
_ERROR_LINE_RE = re.compile(r"^E\s+(.+)$", re.M)


def _section(text: str, tag: str) -> str:
    m = re.search(rf"<{tag}>\n?(.*?)\n?</{tag}>", text, re.S)
    return m.group(1) if m else ""


def classify(log: str, rules: list[tuple[str, str]]) -> tuple[str, bool]:
    for category, pattern in rules:
        if re.search(pattern, log, re.M):
            return category, True
    return "build_error", False


def _is_project_file(path: str) -> bool:
    p = path.replace("\\", "/")
    return not (p.startswith("/") or "site-packages" in p or "/lib/python" in p or p.startswith("<"))


def _is_test_file(path: str) -> bool:
    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    return name.startswith("test_") or name.endswith("_test.py") or "/tests/" in f"/{path}"


def locate(log: str) -> tuple[str | None, int | None]:
    """Pick the most suspicious project frame: the deepest non-test one, else the deepest test one."""
    frames = [(m.group(1), int(m.group(2))) for m in _PYTEST_FRAME_RE.finditer(log)]
    frames += [(m.group(1), int(m.group(2))) for m in _PY_FRAME_RE.finditer(log)]
    frames = [(f.lstrip("./"), line) for f, line in frames if _is_project_file(f)]
    source = [f for f in frames if not _is_test_file(f[0])]
    chosen = source or frames
    return chosen[-1] if chosen else (None, None)


class HeuristicProvider:
    name = "heuristic"

    def __init__(self, model: str = "") -> None:
        self.model = model or "heuristic-v1"
        if self.model not in {"heuristic-v0", "heuristic-v1"}:
            raise ValueError(f"unknown heuristic model {self.model!r} (use heuristic-v0 or heuristic-v1)")
        self._rules = RULES_V0 if self.model == "heuristic-v0" else RULES_V1

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 2048,
        temperature: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        stage = (metadata or {}).get("stage", "")
        prompt = next((m.content for m in messages if m.role == "user"), "")
        log = _section(prompt, "ci_log")
        handler = {"triage": self._triage, "rca": self._rca, "combined": self._combined}.get(stage)
        if handler is None:
            raise LLMError(f"heuristic provider has no rule set for stage {stage!r}")
        content, calls = handler(log, messages, tools or [])
        prompt_tokens = sum(estimate_tokens(m.content) for m in messages)
        completion = content + "".join(json.dumps(c.arguments) for c in calls)
        return LLMResponse(
            content=content,
            tool_calls=calls,
            usage=Usage(prompt_tokens, estimate_tokens(completion)),
            model=self.model,
            stop_reason="tool_use" if calls else "end_turn",
        )

    # -- stages -------------------------------------------------------------

    def _triage(self, log: str, messages: list[Message], tools: list[ToolSpec]) -> tuple[str, list[ToolCall]]:
        category, matched = classify(log, self._rules)
        errors = _ERROR_LINE_RE.findall(log)
        summary = (
            errors[-1].strip()
            if errors
            else next(
                (ln.strip() for ln in reversed(log.splitlines()) if re.search(r"(?i)error|fail", ln)),
                "Unrecognised failure",
            )
        )
        out = {
            "category": category,
            "severity": "high" if category in {"build_error", "infrastructure"} else "medium",
            "summary": summary[:300],
            "failing_tests": sorted(set(_FAILED_RE.findall(log))),
            "actionable": category in ACTIONABLE,
            "recommended_action": RECOMMENDATIONS[category],
            "confidence": 0.85 if matched else 0.3,
        }
        return json.dumps(out), []

    def _rca(self, log: str, messages: list[Message], tools: list[ToolSpec]) -> tuple[str, list[ToolCall]]:
        path, line = locate(log)
        already_read = any(m.role == "tool" for m in messages)
        can_read = any(t.name == "repo_read_file" for t in tools)
        if path and can_read and not already_read:
            args: dict[str, Any] = {"path": path}
            if line:
                args |= {"start_line": max(1, line - 5), "end_line": line + 5}
            return "", [ToolCall(id="heur-1", name="repo_read_file", arguments=args)]

        errors = _ERROR_LINE_RE.findall(log)
        error = errors[-1].strip() if errors else "the failure reported in the log"
        where = f"{path}:{line}" if path else "an unknown location"
        out = {
            "root_cause": f"{error} - deepest project frame is {where}.",
            "culprit_file": path,
            "culprit_line": line,
            "evidence": [e.strip() for e in errors[-3:]],
            "confidence": 0.5 if path else 0.1,
        }
        return json.dumps(out), []

    def _combined(
        self, log: str, messages: list[Message], tools: list[ToolSpec]
    ) -> tuple[str, list[ToolCall]]:
        triage = json.loads(self._triage(log, messages, tools)[0])
        root_cause = json.loads(self._rca(log, messages, [])[0]) if triage["actionable"] else None
        return json.dumps({"triage": triage, "root_cause": root_cause}), []
