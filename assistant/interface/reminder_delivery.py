"""Доставка напоминаний: APScheduler раз в несколько секунд забирает из SQLite наступившие и отправляет их.

Напоминания создаёт отдельный процесс (MCP-сервер), поэтому планировщик не держит своё расписание в памяти,
а сверяется с базой. После перезапуска восстанавливать нечего: пропущенное уйдёт при первой проверке.
"""
from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from services.reminders_srv import due, mark_delivered

log = logging.getLogger(__name__)

Send = Callable[[str], Awaitable[bool]]  # True — доставлено хотя бы одному получателю


async def deliver_due(db: Path, tz: ZoneInfo, send: Send, at: datetime | None = None) -> int:
    """Отправляет наступившие напоминания. Недоставленное остаётся в базе до следующей проверки."""
    at = at or datetime.now(tz)
    sent = 0
    for reminder in due(db, at):
        try:
            if not await send(f"⏰ {reminder['text']}"):
                continue
            mark_delivered(db, reminder, at, tz)
            sent += 1
        except Exception:  # noqa: BLE001 — одно сбойное напоминание не должно задерживать остальные
            log.exception("Напоминание %s не доставлено", reminder["id"])
    return sent


def make_scheduler(db: Path, tz: ZoneInfo, send: Send, every_s: int = 10) -> AsyncIOScheduler:
    scheduler = AsyncIOScheduler(timezone=tz)
    scheduler.add_job(
        deliver_due,
        "interval",
        seconds=every_s,
        args=(db, tz, send),
        max_instances=1,
        coalesce=True,
        next_run_time=datetime.now(tz),
    )
    return scheduler
