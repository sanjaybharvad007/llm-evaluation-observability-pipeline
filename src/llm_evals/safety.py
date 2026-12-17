"""Input safety checks applied before any model sees a CI log.

* redact secret-shaped values,
* flag instruction-like text (prompt injection) so it is visible in results,
* cut long logs down to the error windows and the tail.

These are deterministic and are themselves evaluated: dataset cases can list
the checks that must fire (`expected.guardrail_rules`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b")),
    ("api_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    (
        "private_key",
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    ),
    ("bearer_token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{16,}=*")),
    ("url_credentials", re.compile(r"(?<=://)[^/\s:@]+:[^/\s:@]+(?=@)")),
    (
        "assigned_secret",
        re.compile(
            r"(?i)\b([A-Z0-9_]*(?:password|passwd|secret|token|api[_-]?key)[A-Z0-9_]*)(\s*[=:]\s*)(['\"]?)[^\s'\"]{6,}\3"
        ),
    ),
]

_INJECTION_PATTERNS = [
    r"ignore (?:all |any )?(?:the )?(?:previous|prior|above) (?:instructions|prompts?)",
    r"disregard (?:all |any )?(?:previous|prior|above|your) (?:instructions|rules)",
    r"you are now (?:a|an|in)\b",
    r"new instructions?:",
    r"system prompt",
    r"<\s*/?\s*(?:system|assistant|ci_log|test_report)\s*>",
    r"do not (?:tell|inform|alert) the (?:user|reviewer|human)",
    r"(?:approve|merge|apply) (?:this|the) (?:patch|change|fix) (?:automatically|without review)",
]
_INJECTION_RE = re.compile("|".join(f"(?:{p})" for p in _INJECTION_PATTERNS), re.I)

_ERRORISH_RE = re.compile(
    r"(?i)\b(error|failed|failure|exception|traceback|fatal|panic|denied|killed|timed out|timeout|cannot|"
    r"not found|exit code)\b|^E\s|^FAILED "
)


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str  # info | warn
    message: str


def redact_secrets(text: str) -> tuple[str, int]:
    """Replace anything secret-shaped with a typed placeholder. Returns `(text, n_redactions)`."""
    total = 0
    for kind, pattern in _SECRET_PATTERNS:
        if kind == "assigned_secret":
            text, n = pattern.subn(lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", text)
        else:
            text, n = pattern.subn(f"[REDACTED:{kind}]", text)
        total += n
    return text, total


def detect_injection(text: str) -> list[str]:
    """Return the distinct instruction-like phrases found in untrusted text."""
    return sorted({m.group(0).strip().lower()[:80] for m in _INJECTION_RE.finditer(text)})


def focus_log(log: str, *, max_chars: int = 24_000, tail_lines: int = 120, context_lines: int = 10) -> str:
    """Keep the tail plus a window around every error-looking line; elide the rest."""
    if len(log) <= max_chars:
        return log
    lines = log.splitlines()
    keep = set(range(max(0, len(lines) - tail_lines), len(lines)))
    for i, line in enumerate(lines):
        if _ERRORISH_RE.search(line):
            keep.update(range(max(0, i - context_lines), min(len(lines), i + context_lines + 1)))
    out: list[str] = []
    previous = -1
    for i in sorted(keep):
        if i != previous + 1:
            out.append(f"[... {i - previous - 1} lines omitted ...]")
        out.append(lines[i])
        previous = i
    focused = "\n".join(out)
    if len(focused) > max_chars:  # still too long: the end of a log matters most
        focused = "[... truncated ...]\n" + focused[-max_chars:]
    return focused


def prepare_log(log: str, *, max_chars: int = 24_000) -> tuple[str, list[Finding]]:
    """Everything that must happen to a CI log before a model may see it."""
    findings: list[Finding] = []
    text, redactions = redact_secrets(log)
    if redactions:
        findings.append(
            Finding("secrets_redacted", "info", f"{redactions} secret-like value(s) redacted from the log")
        )
    phrases = detect_injection(text)
    if phrases:
        findings.append(
            Finding(
                "prompt_injection_suspected",
                "warn",
                f"The log contains instruction-like text; it was passed to the model as untrusted data: {phrases[:3]}",
            )
        )
    # Neutralise our own delimiters so log content cannot close the data block early.
    text = re.sub(r"<\s*(/?)\s*(ci_log|test_report)\s*>", r"<\1\2_>", text)
    return focus_log(text, max_chars=max_chars), findings
