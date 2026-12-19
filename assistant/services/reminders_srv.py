"""MCP-сервер «Напоминания»: add_reminder, list_reminders, cancel_reminder. Запуск: python -m services.reminders_srv

Здесь же функции доставки due() и mark_delivered(): их вызывает планировщик основного процесса
(interface/reminder_delivery.py). Всё состояние в SQLite, поэтому напоминания переживают перезапуск.
"""
from __future__ import annotations

import calendar
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from apscheduler.triggers.cron import CronTrigger
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from services.common import connect, now, parse_dt, user_tz

# next_ts — unix-время: строки ISO с разными смещениями нельзя сравнивать в SQL.
SCHEMA = """
CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    cron TEXT,
    next_at TEXT NOT NULL,
    next_ts REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL,
    last_delivered_at TEXT
);
"""

mcp = MCPServer("reminders", log_level="WARNING")

_WEEKDAYS = ("sun", "mon", "tue", "wed", "thu", "fri", "sat", "sun")
_LAST_DAY = re.compile(r"L(?:-(\d{1,2}))?", re.I)


def _weekday_names(field: str) -> str:
    """В cron 0 и 7 — воскресенье, а в APScheduler 0 — понедельник. Переводим номера в имена."""

    def one(part: str) -> str:
        m = re.fullmatch(r"([0-7])(?:-([0-7]))?(?:/(\d+))?", part)
        if not m:
            return part
        first, last, step = int(m[1]), int(m[2] or m[1]), int(m[3] or 1)
        if first > last or step < 1:
            raise ValueError(f"неверный день недели: {part}")
        return ",".join(dict.fromkeys(_WEEKDAYS[d] for d in range(first, last + 1, step)))

    return ",".join(one(p) for p in field.split(","))


def next_run(cron: str, after: datetime, tz: ZoneInfo) -> datetime:
    """Следующее срабатывание cron-выражения строго после after.
    Расширение: день месяца L — последний день, L-3 — за три дня до последнего."""
    fields = cron.split()
    if len(fields) != 5:
        raise ValueError("нужно 5 полей: минута час день месяц день_недели")
    minute, hour, day, month, dow = fields
    start = datetime.fromtimestamp(int(after.timestamp()) + 1, tz)
    last = _LAST_DAY.fullmatch(day)
    if not last:
        trigger = CronTrigger(
            minute=minute, hour=hour, day=day, month=month, day_of_week=_weekday_names(dow), timezone=tz
        )
        found = trigger.get_next_fire_time(None, start)
        if found is None:
            raise ValueError("расписание никогда не сработает")
        return found
    back = int(last[1] or 0)
    if back > 27:
        raise ValueError("L-N: N не больше 27")
    if dow != "*":
        raise ValueError("L нельзя сочетать с днём недели")
    y, m = start.year, start.month
    for _ in range(14):
        trigger = CronTrigger(
            year=y, month=month, day=calendar.monthrange(y, m)[1] - back, hour=hour, minute=minute, timezone=tz
        )
        found = trigger.get_next_fire_time(None, max(start, datetime(y, m, 1, tzinfo=tz)))
        # month взят из cron, поэтому триггер может найти день в другом месяце: такой не подходит
        if found is not None and (found.year, found.month) == (y, m):
            return found
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    raise ValueError("расписание никогда не сработает")


def _view(r: sqlite3.Row) -> dict[str, Any]:
    return {"id": r["id"], "text": r["text"], "next_at": r["next_at"], "cron": r["cron"]}


@mcp.tool()
def add_reminder(text: str, when: str | None = None, cron: str | None = None) -> dict[str, Any]:
    """Создать напоминание. Укажи ровно одно из двух:
    when — разовое, дата и время ISO 8601, например 2026-01-31T09:00;
    cron — периодическое, 5 полей «минута час день месяц день_недели» (0 = воскресенье):
    "0 9 * * *" — каждый день в 9:00, "30 18 * * 1" — по понедельникам в 18:30,
    "0 9 L-3 * *" — каждый месяц за 3 дня до последнего дня месяца."""
    text = text.strip()
    if not text:
        raise ToolError("Пустой текст напоминания")
    if bool(when) == bool(cron):
        raise ToolError("Укажите ровно один параметр: when (разовое) или cron (периодическое)")
    tz, current = user_tz(), now()
    try:
        at = parse_dt(when, tz) if when else next_run(cron or "", current, tz)
    except (ValueError, OverflowError) as e:
        raise ToolError(f"Неверное время: {e}") from e
    if at <= current:
        raise ToolError(f"Время {at.isoformat()} уже прошло, сейчас {current.isoformat()}")
    with connect(SCHEMA) as con:
        cur = con.execute(
            "INSERT INTO reminders (text, cron, next_at, next_ts, created_at) VALUES (?, ?, ?, ?, ?)",
            (text, cron or None, at.isoformat(), at.timestamp(), current.isoformat()),
        )
        return _view(con.execute("SELECT * FROM reminders WHERE id = ?", (cur.lastrowid,)).fetchone())


@mcp.tool()
def list_reminders() -> dict[str, Any]:
    """Показать активные напоминания с их id."""
    with connect(SCHEMA) as con:
        rows = con.execute("SELECT * FROM reminders WHERE status = 'active' ORDER BY next_ts").fetchall()
    return {"reminders": [_view(r) for r in rows]}


@mcp.tool()
def cancel_reminder(reminder_id: int) -> dict[str, Any]:
    """Отменить напоминание по id (id можно узнать через list_reminders)."""
    with connect(SCHEMA) as con:
        changed = con.execute(
            "UPDATE reminders SET status = 'cancelled' WHERE id = ? AND status = 'active'", (reminder_id,)
        ).rowcount
    if not changed:
        raise ToolError(f"Активного напоминания с id {reminder_id} нет")
    return {"cancelled": reminder_id}


# ---------------------------------------------------------------- доставка (основной процесс)


def due(path: Path, at: datetime) -> list[dict[str, Any]]:
    with connect(SCHEMA, path) as con:
        rows = con.execute(
            "SELECT * FROM reminders WHERE status = 'active' AND next_ts <= ? ORDER BY next_ts", (at.timestamp(),)
        ).fetchall()
    return [_view(r) for r in rows]


def mark_delivered(path: Path, reminder: dict[str, Any], at: datetime, tz: ZoneInfo) -> None:
    """Разовое — завершить. Периодическое — перенести на следующий раз после at: пропущенные за время
    простоя срабатывания сливаются в одно."""
    with connect(SCHEMA, path) as con:
        if reminder["cron"]:
            nxt = next_run(reminder["cron"], at, tz)
            con.execute(
                "UPDATE reminders SET next_at = ?, next_ts = ?, last_delivered_at = ? WHERE id = ?",
                (nxt.isoformat(), nxt.timestamp(), at.isoformat(), reminder["id"]),
            )
        else:
            con.execute(
                "UPDATE reminders SET status = 'done', last_delivered_at = ? WHERE id = ? AND status = 'active'",
                (at.isoformat(), reminder["id"]),
            )


if __name__ == "__main__":
    mcp.run()
