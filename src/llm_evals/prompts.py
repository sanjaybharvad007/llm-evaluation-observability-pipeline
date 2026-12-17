"""Versioned prompt registry.

Prompts are files, not string literals: `prompts/<version>/<stage>.md`, each
with a `# system` and a `# user` section and `{{placeholders}}`. The version
is recorded on every model call, so quality can be compared across prompt
revisions. A version only needs the files it changes; the rest fall back to v1.
"""

from __future__ import annotations

import re
from pathlib import Path

BASE_VERSION = "v1"
_PLACEHOLDER_RE = re.compile(r"\{\{(\w+)\}\}")
_SECTION_RE = re.compile(r"^# (system|user)\s*$", re.M)


class PromptRegistry:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _load(self, stage: str, version: str) -> str:
        for v in (version, BASE_VERSION):
            path = self.root / v / f"{stage}.md"
            if path.exists():
                return path.read_text()
        raise FileNotFoundError(f"no prompt for stage {stage!r} (version {version!r}) under {self.root}")

    def render(self, stage: str, version: str, **variables: object) -> tuple[str, str]:
        """Return `(system, user)` with placeholders filled in a single pass."""
        parts = _SECTION_RE.split(self._load(stage, version))
        sections = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
        if set(sections) != {"system", "user"}:
            raise ValueError(f"prompt {stage!r} must have exactly one '# system' and one '# user' section")

        def fill(template: str) -> str:
            def sub(match: re.Match[str]) -> str:
                key = match.group(1)
                if key not in variables:
                    raise KeyError(f"prompt {stage!r} needs variable {key!r}")
                return str(variables[key])

            # Single pass: substituted values are never re-scanned for placeholders.
            return _PLACEHOLDER_RE.sub(sub, template)

        return fill(sections["system"]), fill(sections["user"])
