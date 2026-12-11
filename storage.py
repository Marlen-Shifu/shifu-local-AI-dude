"""Файловая структура задач: state.json, логи, сбор контекста с фильтрацией секретов,
безопасная запись файлов (защита от path traversal)."""

from __future__ import annotations

import fnmatch
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from config import AI_DIR_NAME

TASK_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")

TASK_STATUSES = (
    "created",
    "planned",
    "in_progress",
    "checks_failed",
    "ready_for_review",
    "changes_requested",
    "done",
)
STEP_STATUSES = ("pending", "in_progress", "done", "failed")
USAGE_ROLES = ("planner", "executor", "reviewer")

REVIEW_HEADER_RE = re.compile(r"^## Review #\d+", re.MULTILINE)


class StorageError(Exception):
    """Ошибка работы с хранилищем задач."""


class SecurityError(Exception):
    """Попытка выйти за пределы репозитория или затронуть защищенный файл."""


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_task_id(task_id: str) -> str:
    if not task_id or not TASK_ID_RE.match(task_id):
        raise StorageError(
            f"Некорректный TASK_ID '{task_id}': допустимы только латиница, цифры, '-' и '_'."
        )
    return task_id


# --------------------------------------------------------------------------- state


def new_state(task_id: str) -> dict:
    now = utc_now()
    return {
        "task_id": task_id,
        "status": "created",
        "created_at": now,
        "updated_at": now,
        "steps": [],
        "checks": [],
        "reviews": [],
        "usage": {
            role: {"prompt_tokens": 0, "completion_tokens": 0, "estimated_cost_usd": 0.0}
            for role in USAGE_ROLES
        },
    }


def add_usage(state: dict, role: str, prompt_tokens: int, completion_tokens: int, role_cfg: dict) -> None:
    usage = state.setdefault("usage", {}).setdefault(
        role, {"prompt_tokens": 0, "completion_tokens": 0, "estimated_cost_usd": 0.0}
    )
    usage["prompt_tokens"] += int(prompt_tokens or 0)
    usage["completion_tokens"] += int(completion_tokens or 0)
    cost = (prompt_tokens or 0) * float(role_cfg.get("input_price_per_1m", 0) or 0) / 1_000_000
    cost += (completion_tokens or 0) * float(role_cfg.get("output_price_per_1m", 0) or 0) / 1_000_000
    usage["estimated_cost_usd"] = round(usage["estimated_cost_usd"] + cost, 6)


def set_status(state: dict, status: str) -> None:
    if status not in TASK_STATUSES:
        raise StorageError(f"Недопустимый статус задачи: {status}")
    state["status"] = status


def atomic_write_text(path: Path, text: str) -> None:
    """Запись через временный файл + os.replace(): файл никогда не остается наполовину записанным."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class TaskStorage:
    """Доступ к файлам одной задачи `.ai-tasks/<TASK_ID>/`."""

    def __init__(self, root: Path, task_id: str):
        self.root = Path(root).resolve()
        self.task_id = validate_task_id(task_id)
        self.dir = self.root / AI_DIR_NAME / task_id
        self.logs_dir = self.dir / "logs"
        self.spec_path = self.dir / "spec.md"
        self.plan_path = self.dir / "plan.md"
        self.state_path = self.dir / "state.json"
        self.review_path = self.dir / "review.md"
        self.options_path = self.dir / "options.md"

    # --- lifecycle
    def exists(self) -> bool:
        return self.state_path.exists()

    def create(self) -> dict:
        if self.exists():
            raise StorageError(f"Задача {self.task_id} уже существует: {self.dir}")
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        state = new_state(self.task_id)
        self.save_state(state)
        return state

    def require(self) -> None:
        if not self.exists():
            raise StorageError(
                f"Задача {self.task_id} не найдена. Создайте ее: python orchestrator.py new --task {self.task_id} ..."
            )

    # --- state
    def load_state(self) -> dict:
        self.require()
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise StorageError(f"Поврежден {self.state_path}: {exc}") from exc

    def save_state(self, state: dict) -> None:
        state["updated_at"] = utc_now()
        self.dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self.state_path, json.dumps(state, ensure_ascii=False, indent=2) + "\n")

    # --- text files
    @staticmethod
    def _read(path: Path) -> str:
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def read_spec(self) -> str:
        return self._read(self.spec_path)

    def write_spec(self, text: str) -> None:
        atomic_write_text(self.spec_path, text.rstrip() + "\n")

    def read_plan(self) -> str:
        return self._read(self.plan_path)

    def write_plan(self, text: str) -> None:
        atomic_write_text(self.plan_path, text.rstrip() + "\n")

    def append_review(self, review_id: int, verdict: str, text: str) -> None:
        existing = self._read(self.review_path)
        block = f"## Review #{review_id} — {utc_now()} — {verdict}\n\n{text.strip()}\n"
        new = (existing.rstrip() + "\n\n" + block) if existing.strip() else (
            f"# Ревью задачи {self.task_id}\n\n" + block
        )
        atomic_write_text(self.review_path, new)

    def last_review(self) -> str:
        text = self._read(self.review_path)
        if not text.strip():
            return ""
        starts = [m.start() for m in REVIEW_HEADER_RE.finditer(text)]
        return text[starts[-1]:].strip() if starts else text.strip()

    # --- logs
    def next_log_path(self, prefix: str, ext: str) -> tuple[int, Path]:
        """Следующий свободный номер лога вида `<prefix>_NNN.<ext>`."""
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)\.{re.escape(ext)}$")
        nums = [int(m.group(1)) for p in self.logs_dir.iterdir() if (m := pattern.match(p.name))]
        n = max(nums, default=0) + 1
        return n, self.logs_dir / f"{prefix}_{n:03d}.{ext}"

    def latest_log(self, prefix: str, ext: str) -> Path | None:
        if not self.logs_dir.exists():
            return None
        pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)\.{re.escape(ext)}$")
        found = [(int(m.group(1)), p) for p in self.logs_dir.iterdir() if (m := pattern.match(p.name))]
        return max(found)[1] if found else None

    def rel(self, path: Path) -> str:
        """Путь относительно корня репозитория в POSIX-виде (для state.json)."""
        return Path(path).resolve().relative_to(self.root).as_posix()


class TaskLock:
    """Межпроцессная блокировка задачи (.ai-tasks/<ID>/.lock): CLI и веб-интерфейс
    не могут одновременно выполнять действия над одной задачей."""

    STALE_SECONDS = 6 * 3600  # для Windows, где проверить pid без риска нельзя

    def __init__(self, st: "TaskStorage"):
        self.st = st
        self.path = st.dir / ".lock"
        self.pid = os.getpid()

    def _holder(self) -> int | None:
        try:
            return int(self.path.read_text(encoding="utf-8").split()[0])
        except (OSError, ValueError, IndexError):
            return None

    def _is_stale(self) -> bool:
        pid = self._holder()
        if pid is None:
            return True
        if os.name == "nt":
            try:
                return (datetime.now().timestamp() - self.path.stat().st_mtime) > self.STALE_SECONDS
            except OSError:
                return True
        try:
            os.kill(pid, 0)  # сигнал 0 только проверяет, жив ли процесс
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        return False

    def __enter__(self):
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if self._is_stale():
                    self.path.unlink(missing_ok=True)
                    continue
                raise StorageError(
                    f"Над задачей {self.st.task_id} уже выполняется действие (pid {self._holder()}). "
                    f"Если это не так, удалите {self.path}"
                )
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(f"{self.pid} {utc_now()}\n")
            return self
        raise StorageError(f"Не удалось захватить блокировку {self.path}")

    def __exit__(self, *exc):
        if self._holder() == self.pid:
            self.path.unlink(missing_ok=True)
        return False


MEMORY_FILE_NAME = "memory.md"
MEMORY_TEMPLATE = """# Память проекта

Этот файл добавляется в каждый запрос к моделям. Пишите кратко.

## О проекте
- Что это:
- Стек:

## Договоренности
- Стиль кода, тесты, ветки:

## Принятые решения
-
"""


def memory_path(root: Path) -> Path:
    return Path(root) / AI_DIR_NAME / MEMORY_FILE_NAME


def ensure_memory(root: Path) -> Path:
    path = memory_path(root)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, MEMORY_TEMPLATE)
    return path


def load_memory(root: Path, max_chars: int = 6000) -> str:
    """Глобальная память пользователя (~/.task-orchestrator/memory.md) + память проекта."""
    from registry import global_memory_path  # локальный импорт: registry зависит от storage

    parts = []
    for title, path in (("Общее (все проекты)", global_memory_path()), ("Этот проект", memory_path(root))):
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if text and text not in (MEMORY_TEMPLATE.strip(),):
            parts.append(f"## {title}\n{text}")
    joined = "\n\n".join(parts)
    return joined[:max_chars]


def next_task_id(root: Path, prefix: str = "TASK") -> str:
    base = Path(root) / AI_DIR_NAME
    nums = [0]
    if base.is_dir():
        for p in base.iterdir():
            m = re.match(rf"^{prefix}-(\d+)$", p.name)
            if m:
                nums.append(int(m.group(1)))
    return f"{prefix}-{max(nums) + 1:03d}"


def list_task_ids(root: Path) -> list[str]:
    base = Path(root) / AI_DIR_NAME
    if not base.is_dir():
        return []
    return sorted(
        p.name for p in base.iterdir()
        if p.is_dir() and TASK_ID_RE.match(p.name) and (p / "state.json").exists()
    )


# --------------------------------------------------------------- secrets / ignore


def is_ignored(rel_path: str | PurePosixPath, patterns: list[str]) -> bool:
    """True, если любой компонент пути или весь путь совпадает с одним из ignore_patterns.

    Сравнение регистронезависимое (".ENV" на Windows/macOS — тот же файл, что ".env").
    """
    rel = PurePosixPath(str(rel_path).replace("\\", "/"))
    parts = [p.lower() for p in rel.parts if p not in ("", ".")]
    full = "/".join(parts)
    for pat in patterns:
        pat_l = pat.lower().strip("/")
        if not pat_l:
            continue
        if "/" in pat_l:
            if fnmatch.fnmatchcase(full, pat_l) or fnmatch.fnmatchcase(full, pat_l + "/*"):
                return True
            continue
        if any(fnmatch.fnmatchcase(part, pat_l) for part in parts):
            return True
    return False


def resolve_inside_root(root: Path, rel_path: str, allow_root: bool = False) -> Path:
    """Нормализует путь через resolve() и проверяет, что он строго внутри root.

    allow_root=True разрешает сам корень (только для чтения каталога как контекста)."""
    root = Path(root).resolve()
    if not rel_path or not str(rel_path).strip():
        raise SecurityError("Пустой путь к файлу.")
    if "\x00" in rel_path:
        raise SecurityError(f"Недопустимый символ в пути: {rel_path!r}")
    target = (root / rel_path).resolve()
    if allow_root and target == root:
        return target
    if root not in target.parents:
        raise SecurityError(f"Путь выходит за пределы репозитория: {rel_path}")
    return target


@dataclass
class ContextResult:
    text: str = ""
    included: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (путь, причина)
    truncated: list[str] = field(default_factory=list)


def _iter_candidate_files(root: Path, paths: list[str], patterns: list[str], result: ContextResult):
    seen: set[Path] = set()
    for raw in paths:
        try:
            target = resolve_inside_root(root, raw, allow_root=True)
        except SecurityError as exc:
            result.skipped.append((raw, str(exc)))
            continue
        rel = target.relative_to(root).as_posix() if target != root else "."
        # Проверяем и исходный путь, и итоговый (на случай симлинка на секрет).
        if is_ignored(rel, patterns) or is_ignored(raw, patterns):
            result.skipped.append((raw, "совпадает с ignore_patterns"))
            continue
        if not target.exists():
            result.skipped.append((raw, "файл не существует"))
            continue
        if target.is_dir():
            for dirpath, dirnames, filenames in os.walk(target):
                dp = Path(dirpath)
                dirnames[:] = sorted(
                    d for d in dirnames
                    if not is_ignored((dp / d).relative_to(root).as_posix(), patterns)
                    and d != AI_DIR_NAME
                )
                for fn in sorted(filenames):
                    fp = (dp / fn).resolve()
                    if root not in fp.parents:
                        continue
                    frel = fp.relative_to(root).as_posix()
                    if is_ignored(frel, patterns) or is_ignored((dp / fn).relative_to(root).as_posix(), patterns):
                        result.skipped.append((frel, "совпадает с ignore_patterns"))
                        continue
                    if fp not in seen:
                        seen.add(fp)
                        yield frel, fp
        elif target not in seen:
            seen.add(target)
            yield rel, target


def collect_context(root: Path, paths: list[str], context_cfg: dict) -> ContextResult:
    """Читает файлы для контекста LLM с фильтрацией секретов и усечением.

    Файлы из ignore_patterns не открываются вообще (проверка до чтения).
    """
    root = Path(root).resolve()
    patterns = list(context_cfg.get("ignore_patterns", []))
    max_file = int(context_cfg["max_file_chars"])
    budget = int(context_cfg["max_total_chars"])
    result = ContextResult()
    chunks: list[str] = []

    for rel, path in _iter_candidate_files(root, paths, patterns, result):
        if budget <= 0:
            result.skipped.append((rel, "превышен max_total_chars"))
            continue
        try:
            raw = path.read_bytes()
        except OSError as exc:
            result.skipped.append((rel, f"ошибка чтения: {exc}"))
            continue
        if b"\x00" in raw[:8192]:
            result.skipped.append((rel, "бинарный файл"))
            continue
        content = raw.decode("utf-8", errors="replace")
        limit = min(max_file, budget)
        marker = ""
        if len(content) > limit:
            content = content[:limit]
            marker = f"\n... [усечено: показано {limit} из {len(raw)} символов]"
            result.truncated.append(rel)
        budget -= len(content)
        chunks.append(f"### Файл: {rel}\n```\n{content}{marker}\n```")
        result.included.append(rel)

    result.text = "\n\n".join(chunks)
    return result


# ---------------------------------------------------------------- apply file blocks

FILE_BLOCK_RE = re.compile(
    r"<<<FILE:\s*(?P<path>[^\n>]+?)\s*>>>[ \t]*\r?\n(?P<body>.*?)(?:\r?\n)?<<<END_FILE>>>",
    re.DOTALL,
)
_FENCE_RE = re.compile(r"^```[^\n]*\n(?P<inner>.*)\n```\s*$", re.DOTALL)


def parse_file_blocks(text: str) -> list[tuple[str, str]]:
    """Извлекает блоки `<<<FILE: path>>> ... <<<END_FILE>>>` из ответа модели."""
    blocks = []
    for m in FILE_BLOCK_RE.finditer(text or ""):
        path = m.group("path").strip().strip("`'\"")
        body = m.group("body")
        fence = _FENCE_RE.match(body.strip("\n"))
        if fence:  # модель обернула содержимое в ``` — снимаем обертку
            body = fence.group("inner")
        if body and not body.endswith("\n"):
            body += "\n"
        blocks.append((path, body))
    return blocks


def apply_file_blocks(root: Path, blocks: list[tuple[str, str]], patterns: list[str]) -> list[str]:
    """Записывает файлы. Сначала валидирует ВСЕ пути — при любой ошибке ничего не пишется."""
    root = Path(root).resolve()
    planned: list[tuple[Path, str, str]] = []
    for rel_path, content in blocks:
        target = resolve_inside_root(root, rel_path)
        rel = target.relative_to(root).as_posix()
        if is_ignored(rel, patterns) or is_ignored(rel_path, patterns):
            raise SecurityError(f"Запись в защищенный файл запрещена (ignore_patterns): {rel_path}")
        if rel.split("/")[0] == AI_DIR_NAME:
            raise SecurityError(f"Запись в служебный каталог {AI_DIR_NAME} запрещена: {rel_path}")
        if target.exists() and target.is_dir():
            raise SecurityError(f"Путь указывает на каталог: {rel_path}")
        planned.append((target, rel, content))

    written = []
    for target, rel, content in planned:
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(target, content)
        written.append(rel)
    return written
