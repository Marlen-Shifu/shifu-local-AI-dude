"""Запуск команд проверки (линтеры, тесты) через subprocess."""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

TIMEOUT_RETURN_CODE = 124


@dataclass
class CheckResult:
    command: str
    returncode: int
    stdout: str
    stderr: str
    duration: float
    timed_out: bool = False

    @property
    def passed(self) -> bool:
        return self.returncode == 0 and not self.timed_out


def _to_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def run_command(command: str, cwd: Path, timeout: float) -> CheckResult:
    start = time.monotonic()
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return CheckResult(command, proc.returncode, proc.stdout, proc.stderr, time.monotonic() - start)
    except subprocess.TimeoutExpired as exc:
        return CheckResult(
            command,
            TIMEOUT_RETURN_CODE,
            _to_text(exc.stdout),
            _to_text(exc.stderr) + f"\n[orchestrator] команда прервана по таймауту {timeout}с",
            time.monotonic() - start,
            timed_out=True,
        )
    except OSError as exc:
        return CheckResult(command, 127, "", f"[orchestrator] не удалось запустить: {exc}", time.monotonic() - start)


def run_checks(commands: list[str], cwd: Path, timeout: float, on_result=None) -> list[CheckResult]:
    """Выполняет все команды последовательно (не останавливается на первой ошибке)."""
    results = []
    for cmd in commands:
        res = run_command(cmd, cwd, timeout)
        results.append(res)
        if on_result:
            on_result(res)
    return results


def format_check_log(results: list[CheckResult], timestamp: str) -> str:
    lines = [f"# Check run {timestamp}", ""]
    if not results:
        lines.append("(в config.json нет команд проверки)")
    for i, r in enumerate(results, 1):
        status = "PASSED" if r.passed else ("TIMEOUT" if r.timed_out else "FAILED")
        lines += [
            "=" * 72,
            f"[{i}] $ {r.command}",
            f"exit code: {r.returncode}  status: {status}  duration: {r.duration:.2f}s",
            "-" * 30 + " stdout " + "-" * 30,
            r.stdout.rstrip(),
            "-" * 30 + " stderr " + "-" * 30,
            r.stderr.rstrip(),
            "",
        ]
    passed = all(r.passed for r in results)
    lines.append(f"RESULT: {'PASSED' if passed else 'FAILED'}")
    return "\n".join(lines) + "\n"
