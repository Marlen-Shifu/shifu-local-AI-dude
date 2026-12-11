"""Реестр проектов пользователя: ~/.task-orchestrator/projects.json и общая память memory.md.

Каталог можно переопределить переменной окружения TASK_ORCH_HOME (используется в тестах).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import config as cfgmod
import storage

GLOBAL_MEMORY_TEMPLATE = """# Общая память

Добавляется в запросы по всем проектам: кто вы, как любите работать, общие правила.

- Язык ответов: русский
- Основной стек: Python
"""


class RegistryError(Exception):
    pass


def home() -> Path:
    env = os.environ.get("TASK_ORCH_HOME")
    return Path(env).expanduser() if env else Path.home() / ".task-orchestrator"


def global_memory_path() -> Path:
    return home() / "memory.md"


def _projects_file() -> Path:
    return home() / "projects.json"


def _load() -> list[dict]:
    path = _projects_file()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RegistryError(f"Поврежден {path}: {exc}") from exc
    return data.get("projects", []) if isinstance(data, dict) else []


def _save(projects: list[dict]) -> None:
    home().mkdir(parents=True, exist_ok=True)
    storage.atomic_write_text(
        _projects_file(), json.dumps({"projects": projects}, ensure_ascii=False, indent=2) + "\n"
    )


def ensure_home() -> None:
    home().mkdir(parents=True, exist_ok=True)
    if not global_memory_path().exists():
        storage.atomic_write_text(global_memory_path(), GLOBAL_MEMORY_TEMPLATE)


def _slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-").lower()
    return slug or "project"


def list_projects() -> list[dict]:
    return _load()


def get_project(project_id: str) -> dict:
    for p in _load():
        if p["id"] == project_id:
            return p
    raise RegistryError(f"Проект '{project_id}' не найден.")


def add_project(path: str, name: str | None = None) -> dict:
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise RegistryError(f"Каталог не существует: {root}")
    projects = _load()
    for p in projects:
        if Path(p["path"]) == root:
            return p
    name = (name or root.name).strip()
    base = _slug(name)
    pid, n = base, 2
    existing = {p["id"] for p in projects}
    while pid in existing:
        pid, n = f"{base}-{n}", n + 1
    if not cfgmod.config_path(root).exists():
        cfgmod.init_config(root)
    storage.ensure_memory(root)
    project = {"id": pid, "name": name, "path": str(root)}
    projects.append(project)
    _save(projects)
    return project


# ------------------------------------------------------------------ secrets (API keys)

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


def _secrets_file() -> Path:
    return home() / "secrets.json"


def _load_secrets() -> dict:
    try:
        data = json.loads(_secrets_file().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def get_secret(name: str) -> str:
    """Ключ из переменной окружения, иначе из ~/.task-orchestrator/secrets.json."""
    return os.environ.get(name, "").strip() or str(_load_secrets().get(name, "")).strip()


def secret_status(name: str) -> str:
    """'env' | 'file' | 'missing' — значение ключа наружу не отдается никогда."""
    if os.environ.get(name, "").strip():
        return "env"
    return "file" if str(_load_secrets().get(name, "")).strip() else "missing"


def set_secret(name: str, value: str) -> None:
    if not _ENV_NAME_RE.match(name or ""):
        raise RegistryError(f"Некорректное имя ключа: {name!r}")
    data = _load_secrets()
    value = (value or "").strip()
    if value:
        data[name] = value
    else:
        data.pop(name, None)
    home().mkdir(parents=True, exist_ok=True)
    path = _secrets_file()
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)  # только владелец
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def remove_project(project_id: str) -> None:
    """Убирает проект из списка. Файлы проекта и .ai-tasks не трогаются."""
    projects = _load()
    left = [p for p in projects if p["id"] != project_id]
    if len(left) == len(projects):
        raise RegistryError(f"Проект '{project_id}' не найден.")
    _save(left)
