"""Общее для MCP-серверов: подключение к SQLite, часовой пояс, разбор дат.

Серверы работают отдельными процессами и не наследуют окружение: путь к БД и часовой пояс
передаёт реестр (core/registry.py) через ASSISTANT_DB и ASSISTANT_TZ.
"""
from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def db_path() -> Path:
    path = os.environ.get("ASSISTANT_DB")
    if not path:
        raise RuntimeError("Не задана переменная ASSISTANT_DB (путь к SQLite)")
    return Path(path)


def user_tz() -> ZoneInfo:
    return ZoneInfo(os.environ.get("ASSISTANT_TZ") or "Asia/Almaty")


@contextmanager
def connect(schema: str, path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Одна транзакция: commit при успехе, rollback при исключении; соединение всегда закрывается.
    WAL и ожидание блокировки нужны, потому что с базой работают несколько процессов."""
    p = Path(path) if path else db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p, timeout=10)
    try:
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(schema)
        with con:
            yield con
    finally:
        con.close()


def now(tz: ZoneInfo | None = None) -> datetime:
    return datetime.now(tz or user_tz()).replace(microsecond=0)


def parse_dt(value: str, tz: ZoneInfo | None = None) -> datetime:
    """ISO 8601 -> время в поясе пользователя. Дата без пояса считается местной."""
    tz = tz or user_tz()
    dt = datetime.fromisoformat(value.strip())
    return dt.replace(tzinfo=tz) if dt.tzinfo is None else dt.astimezone(tz)


def norm(text: str) -> str:
    """Ключ для сравнения без учёта регистра (lower() в SQLite не знает кириллицу)."""
    return " ".join(text.split()).casefold().replace("ё", "е")
