"""Repo hygiene: generated test artifacts must stay out of version control.

These tests use git itself. They skip when the tests are run outside a git
checkout (for example from an unpacked source archive).
"""
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent
ARTIFACT = "pytest-of-unknown/pytest-0/test_something0/out.csv"


def _git(*args):
    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    return subprocess.run(
        ["git", "-C", str(REPO), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_gitignore_keeps_existing_entries():
    lines = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    for entry in ("__pycache__/", "*.pyc", ".pytest_cache/", ".env", "pytest-of-*/"):
        assert entry in lines, f".gitignore is missing {entry!r}"


def test_pytest_temp_artifacts_are_ignored_by_git():
    result = _git("check-ignore", "-q", "--no-index", ARTIFACT)
    assert result.returncode == 0, "pytest-of-* artifacts must match a .gitignore rule"


def test_no_pytest_temp_artifacts_are_tracked():
    result = _git("ls-files")
    assert result.returncode == 0, result.stderr
    tracked = [p for p in result.stdout.splitlines() if p.startswith("pytest-of-")]
    assert tracked == [], f"generated pytest artifacts are tracked: {tracked[:3]}"
