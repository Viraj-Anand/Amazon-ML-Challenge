"""Repo hygiene: generated pytest artifacts must stay out of version control.

These checks never run the `git` executable, so they behave the same wherever
PATH is configured differently:

* The ignore rule is checked against .gitignore.
* The "not tracked" rule is checked against the git index (.git/index), which
  lists every staged path. Index versions 2, 3 and 4 are supported.

If the repo has no git metadata at all, the tracked-files test FAILS. Set
IMPORTANT_NO_GIT_OK=1 to skip that test instead (for example, when testing an
unpacked archive that has no .git directory).
"""
import fnmatch
import os
import struct
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent
ARTIFACT_DIR = "pytest-of-unknown"
ARTIFACT = f"{ARTIFACT_DIR}/pytest-0/test_something0/out.csv"
REQUIRED = ("__pycache__/", "*.pyc", ".pytest_cache/", ".env", "pytest-of-*/")
NO_GIT_OPT_OUT = "IMPORTANT_NO_GIT_OK"


def _gitignore_lines():
    return (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()


def _dir_is_ignored(name):
    """Apply the directory-only rules (patterns ending in '/') in order.

    Later rules win, so a '!' negation after a matching rule un-ignores the name.
    """
    ignored = False
    for raw in _gitignore_lines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        negate = line.startswith("!")
        pattern = line[1:] if negate else line
        if not pattern.endswith("/"):
            continue
        if fnmatch.fnmatchcase(name, pattern.rstrip("/")):
            ignored = not negate
    return ignored


def _git_dir():
    """Return the git directory for REPO, or None if there is no git metadata."""
    dotgit = REPO / ".git"
    if dotgit.is_dir():
        return dotgit
    if dotgit.is_file():  # worktrees and submodules use a "gitdir: <path>" file
        text = dotgit.read_text(encoding="utf-8").strip()
        if text.startswith("gitdir:"):
            target = Path(text[len("gitdir:") :].strip())
            if not target.is_absolute():
                target = REPO / target
            return target.resolve()
    return None


def _read_varint(data, pos):
    """Decode git's offset varint (used by index version 4 path prefixes)."""
    byte = data[pos]
    pos += 1
    value = byte & 0x7F
    while byte & 0x80:
        byte = data[pos]
        pos += 1
        value = ((value + 1) << 7) | (byte & 0x7F)
    return value, pos


def _index_paths(data):
    """Return the path of every entry in a git index file (versions 2, 3, 4)."""
    if data[:4] != b"DIRC":
        raise ValueError("not a git index file (missing DIRC signature)")
    version, count = struct.unpack(">II", data[4:12])
    if version not in (2, 3, 4):
        raise ValueError(f"unsupported git index version {version}")

    paths = []
    pos = 12
    prev = b""
    for _ in range(count):
        flags = struct.unpack(">H", data[pos + 60 : pos + 62])[0]
        fixed = 62
        if version >= 3 and flags & 0x4000:  # extended flags present
            fixed += 2
        start = pos + fixed
        if version == 4:
            # Path is stored as "strip count" + NUL-terminated suffix, with no padding.
            strip, start = _read_varint(data, start)
            end = data.index(b"\0", start)
            name = prev[: len(prev) - strip] + data[start:end]
            pos = end + 1
        else:
            namelen = flags & 0xFFF
            end = data.index(b"\0", start) if namelen == 0xFFF else start + namelen
            name = data[start:end]
            # Entries are NUL-padded to a multiple of 8 bytes (at least one NUL).
            pos += (fixed + len(name) + 8) & ~7
        prev = name
        paths.append(name.decode("utf-8", errors="replace"))
    return paths


def test_gitignore_keeps_existing_entries():
    lines = _gitignore_lines()
    for entry in REQUIRED:
        assert entry in lines, f".gitignore is missing {entry!r}"


def test_pytest_temp_artifacts_are_ignored_by_git():
    # Git ignores everything under a directory that matches a directory rule,
    # so checking the top-level directory covers the nested artifact paths.
    top = ARTIFACT.split("/", 1)[0]
    assert _dir_is_ignored(top), (
        f"{top!r} must match a directory rule in .gitignore (for example pytest-of-*/)"
    )


def test_no_pytest_temp_artifacts_are_tracked():
    git_dir = _git_dir()
    if git_dir is None:
        if os.environ.get(NO_GIT_OPT_OUT) == "1":
            pytest.skip(f"{NO_GIT_OPT_OUT}=1: no git metadata, tracked-files check skipped")
        pytest.fail(
            "no git metadata found (.git is missing), so the tracked-files check "
            f"cannot run. Run from a git checkout, or set {NO_GIT_OPT_OUT}=1 to skip it."
        )

    index_path = git_dir / "index"
    if not index_path.exists():
        return  # no index means nothing is staged or tracked

    paths = _index_paths(index_path.read_bytes())
    tracked = [p for p in paths if p.split("/", 1)[0].startswith("pytest-of-")]
    assert tracked == [], f"generated pytest artifacts are tracked: {tracked[:3]}"
