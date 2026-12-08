"""Unit tests for ``plugins.tools.grep_search``."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("pattern", ["--timeout", "-v", "-e foo"])
@pytest.mark.parametrize("glob", [None, "*.py"])
async def test_sandbox_grep_guards_dashed_patterns_and_paths(
    monkeypatch: pytest.MonkeyPatch,
    pattern: str,
    glob: str | None,
) -> None:
    """Patterns or paths starting with ``-`` must not be parsed as grep flags."""
    from plugins.tools import _path_auth, _sandbox
    from plugins.tools.grep_search import grep_search

    commands: list[str] = []

    class _Commands:
        def run(self, command: str, timeout: int = 30) -> SimpleNamespace:
            commands.append(command)
            return SimpleNamespace(stdout="a.py:1: match\n", stderr="", exit_code=0)

    monkeypatch.setattr(_path_auth, "_is_path_allowed", lambda _path, **_kw: (False, "sandbox"))
    monkeypatch.setattr(_sandbox, "sandbox_available", lambda: True)
    monkeypatch.setattr(
        _sandbox, "get_sandbox", lambda: SimpleNamespace(commands=_Commands()),
    )

    out = await grep_search.ainvoke({
        "pattern": pattern,
        "path": "-weird",
        "glob": glob,
    })

    assert "match" in out
    assert len(commands) == 1
    cmd = commands[0]
    assert f"-E -e {_sandbox.shell_quote(pattern)} -- {_sandbox.shell_quote('-weird')}" in cmd, cmd


async def test_local_grep_single_file_uses_filename_heading(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Searching a single file must report its filename, not ``## .``."""
    from plugins.tools.grep_search import grep_search

    workspace = tmp_path / "ws"
    workspace.mkdir()
    target = workspace / "brief.md"
    target.write_text("alpha\nNEEDLE here\nomega\n", encoding="utf-8")
    monkeypatch.setenv("CODING_WORKSPACE_ROOT", str(workspace))

    out = await grep_search.ainvoke({
        "pattern": "NEEDLE",
        "path": str(target),
    })

    assert "## brief.md\n" in out
    assert "## .\n" not in out
    assert ">2: NEEDLE here" in out
