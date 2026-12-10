"""Работа с git: наличие git, статус репозитория, diff (с фильтрацией секретов)."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from config import AI_DIR_NAME
from storage import is_ignored


class GitError(Exception):
    pass


def git_available() -> bool:
    return shutil.which("git") is not None


def run_git(root: Path, args: list[str], check: bool = True) -> str:
    if not git_available():
        raise GitError("git не найден в PATH.")
    proc = subprocess.run(
        ["git", *args],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and proc.returncode != 0:
        raise GitError(f"git {' '.join(args)}: {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout


def is_git_repo(root: Path) -> bool:
    if not git_available():
        return False
    try:
        return run_git(root, ["rev-parse", "--is-inside-work-tree"]).strip() == "true"
    except GitError:
        return False


def has_head(root: Path) -> bool:
    try:
        run_git(root, ["rev-parse", "--verify", "HEAD"])
        return True
    except GitError:
        return False


def get_status(root: Path, patterns: list[str] | None = None) -> str:
    out = run_git(root, ["status", "--short", "--untracked-files=all"])
    lines = []
    for line in out.splitlines():
        path = line[3:].split(" -> ")[-1].strip().strip('"')
        if _skip(path, patterns or []):
            continue
        lines.append(line)
    return "\n".join(lines)


_DIFF_HEADER_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")


def _skip(path: str, patterns: list[str]) -> bool:
    path = path.replace("\\", "/")
    return path.split("/")[0] == AI_DIR_NAME or is_ignored(path, patterns)


def filter_diff(diff: str, patterns: list[str]) -> str:
    """Удаляет из diff секции файлов из ignore_patterns и служебного каталога .ai-tasks."""
    out: list[str] = []
    keep = True
    for line in diff.splitlines(keepends=True):
        m = _DIFF_HEADER_RE.match(line.rstrip("\n"))
        if m:
            keep = not (_skip(m.group(1), patterns) or _skip(m.group(2), patterns))
        if keep:
            out.append(line)
    return "".join(out)


def _untracked_as_diff(root: Path, patterns: list[str], max_file_chars: int) -> str:
    out = run_git(root, ["ls-files", "--others", "--exclude-standard", "-z"])
    parts = []
    for rel in filter(None, out.split("\0")):
        if _skip(rel, patterns):
            continue
        path = Path(root) / rel
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:8192]:
            parts.append(f"diff --git a/{rel} b/{rel}\nnew file (binary)\n")
            continue
        text = raw.decode("utf-8", errors="replace")[:max_file_chars]
        body = "".join(f"+{ln}\n" for ln in text.splitlines())
        parts.append(
            f"diff --git a/{rel} b/{rel}\nnew file (untracked)\n--- /dev/null\n+++ b/{rel}\n{body}"
        )
    return "".join(parts)


def get_diff(root: Path, base: str | None = None, patterns: list[str] | None = None,
             max_file_chars: int = 8000) -> str:
    """Diff относительно base (или HEAD) + содержимое неотслеживаемых файлов."""
    patterns = patterns or []
    if base:
        diff = run_git(root, ["diff", base])
    elif has_head(root):
        diff = run_git(root, ["diff", "HEAD"])
    else:  # репозиторий без коммитов
        diff = run_git(root, ["diff", "--cached"]) + run_git(root, ["diff"])
    diff = filter_diff(diff, patterns)
    untracked = _untracked_as_diff(root, patterns, max_file_chars)
    return (diff + ("\n" if diff and untracked else "") + untracked).strip("\n")
