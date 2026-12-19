"""Проверка вызовов инструментов вне модели, классы действий и журнал.

Классы (таблица 3.5 ТЗ): чтение и изменение выполняются сразу, необратимое и критичное — только после
подтверждения пользователя.
"""
from __future__ import annotations

import enum
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import jsonschema

from core.llm import ToolCall
from core.registry import RegistryError, ToolRegistry, ToolResult
from services.common import connect


class ActionClass(str, enum.Enum):
    READ = "чтение"
    CHANGE = "изменение"
    IRREVERSIBLE = "необратимое"
    CRITICAL = "критичное"

    @property
    def needs_confirm(self) -> bool:
        return self in (ActionClass.IRREVERSIBLE, ActionClass.CRITICAL)


R, C, I = ActionClass.READ, ActionClass.CHANGE, ActionClass.IRREVERSIBLE
TOOL_CLASSES: dict[str, ActionClass] = {
    # календарь
    "list_events": R,
    "find_free_time": R,
    "create_event": C,
    "move_event": C,
    "delete_event": I,
    # напоминания
    "add_reminder": C,
    "list_reminders": R,
    "cancel_reminder": C,
    # покупки
    "add_items": C,
    "list_items": R,
    "mark_bought": C,
    "clear_list": I,
    # расходы
    "add_expense": C,
    "report_expenses": R,
    # умный дом; call_service уточняется по устройству
    "list_devices": R,
    "get_state": R,
    "call_service": C,
    # память
    "memory_save": C,
    "memory_search": R,
    "memory_update": C,
    "memory_forget": I,
}

# Управление без подтверждения — только для заведомо безопасных типов. Всё остальное (замки, сигнализация,
# краны, а также сценарии и группы, у которых неизвестно, что внутри) считается критичным.
SAFE_DOMAINS = {"light", "switch", "climate", "fan", "media_player", "humidifier", "vacuum"}
SAFE_COVERS = {"curtain", "blind", "shade", "shutter", "awning"}
CRITICAL_NAME = re.compile(
    r"\bгаз|замок|замк|сигнализ|ворот|калитк|двер|қақпа|құлып|дабыл|есік"
    r"|(?<![a-z])(gas|lock|alarm|gate|door|garage|siren)(?![a-z])",
    re.I,
)


def device_class(device: dict[str, Any]) -> ActionClass:
    domain = device["entity_id"].split(".")[0]
    name = f"{device['entity_id']} {device.get('name', '')}".replace("_", " ")
    if CRITICAL_NAME.search(name):
        return ActionClass.CRITICAL
    if domain in SAFE_DOMAINS or (domain == "cover" and device.get("device_class") in SAFE_COVERS):
        return ActionClass.CHANGE
    return ActionClass.CRITICAL


@dataclass
class Verdict:
    allowed: bool
    action: ActionClass | None = None
    error: str = ""
    target: str = ""  # название устройства для вопроса о подтверждении

    @property
    def needs_confirm(self) -> bool:
        return self.allowed and self.action is not None and self.action.needs_confirm


class Security:
    def __init__(self, registry: ToolRegistry, max_steps: int = 8):
        self.registry = registry
        self.max_steps = max_steps

    async def check(self, call: ToolCall, step: int = 1) -> Verdict:
        if step > self.max_steps:
            return Verdict(False, error=f"Превышен лимит шагов ({self.max_steps})")
        schema = self.registry.schema(call.name)
        if schema is None:
            return Verdict(False, error=f"Инструмента «{call.name}» не существует")
        if "__invalid_json__" in call.arguments:
            return Verdict(False, error="Аргументы вызова — некорректный JSON")
        unknown = set(call.arguments) - set(schema.get("properties", {}))
        if unknown:
            return Verdict(False, error=f"Неизвестные аргументы: {', '.join(sorted(unknown))}")
        try:
            jsonschema.validate(call.arguments, schema, cls=jsonschema.Draft202012Validator)
        except jsonschema.ValidationError as e:
            where = ".".join(str(p) for p in e.absolute_path)
            return Verdict(False, error=f"Неверные аргументы{f' ({where})' if where else ''}: {e.message}")

        # Инструмент нового сервера, которого нет в таблице: безопаснее спросить.
        action = TOOL_CLASSES.get(call.name, ActionClass.IRREVERSIBLE)
        if call.name not in ("call_service", "get_state"):
            return Verdict(True, action)

        try:
            devices = await self.registry.devices()
        except RegistryError as e:
            return Verdict(False, action, str(e))
        entity_id = call.arguments["entity_id"]
        device = next((d for d in devices if d["entity_id"] == entity_id), None)
        if device is None:
            known = ", ".join(d["entity_id"] for d in devices[:50])
            return Verdict(False, action, f"Устройства {entity_id} не существует. Существующие: {known}")
        if call.name == "call_service":
            action = device_class(device)
        return Verdict(True, action, target=device.get("name", entity_id))


# ---------------------------------------------------------------- подтверждения и данные для модели


def confirm_question(call: ToolCall, verdict: Verdict, lang: str = "ru") -> str:
    """Вопрос пользователю. Составляется кодом из реальных аргументов, а не моделью."""
    kk = lang == "kk"
    if call.name == "clear_list":
        return "Сатып алу тізімін толық тазалау керек пе? Қайтару мүмкін емес." if kk else (
            "Полностью очистить список покупок? Это необратимо."
        )
    args = json.dumps(call.arguments, ensure_ascii=False)
    if call.name == "call_service":
        data = call.arguments.get("data")
        extra = f" {json.dumps(data, ensure_ascii=False)}" if data else ""
        what = f"«{verdict.target}» ({call.arguments['entity_id']}): {call.arguments['service']}{extra}"
        return f"Орындау керек пе? {what}" if kk else f"Выполнить? {what}"
    kind = verdict.action.value if verdict.action else ""
    return f"{call.name} {args} орындау керек пе?" if kk else f"Выполнить {call.name} {args}? Действие: {kind}."


def as_data(tool: str, text: str) -> str:
    """Помечает ответ инструмента как данные. Закрывающий тег внутри данных обезвреживается."""
    body = re.sub(r"<(/?)tool_data", r"<\1tool-data", text, flags=re.I)
    return f'<tool_data tool="{tool}">\n{body}\n</tool_data>'


# ---------------------------------------------------------------- журнал

AUDIT_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    user_id TEXT NOT NULL,
    tool TEXT NOT NULL,
    arguments TEXT NOT NULL,
    action_class TEXT,
    status TEXT NOT NULL,      -- ok | error | rejected (проверка) | declined (пользователь)
    result TEXT NOT NULL,
    model TEXT NOT NULL,
    route TEXT NOT NULL,       -- решение маршрутизатора: цель, этап, причина
    confirmation TEXT NOT NULL -- not_required | accepted | declined
);
"""


class AuditLog:
    def __init__(self, db_path: str | Path, tz: ZoneInfo):
        self.db_path, self.tz = db_path, tz

    def write(
        self,
        *,
        user_id: str,
        call: ToolCall,
        verdict: Verdict,
        result: ToolResult,
        model: str,
        route: str,
        confirmed: bool | None,
    ) -> None:
        if not verdict.allowed:
            status = "rejected"
        elif confirmed is False:
            status = "declined"
        else:
            status = "ok" if result.ok else "error"
        confirmation = {None: "not_required", True: "accepted", False: "declined"}[confirmed]
        with connect(AUDIT_SCHEMA, self.db_path) as con:
            con.execute(
                "INSERT INTO audit (at, user_id, tool, arguments, action_class, status, result, model, route, "
                "confirmation) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    datetime.now(self.tz).isoformat(timespec="seconds"),
                    user_id,
                    call.name,
                    json.dumps(call.arguments, ensure_ascii=False),
                    verdict.action.value if verdict.action else None,
                    status,
                    result.text,
                    model,
                    route,
                    confirmation,
                ),
            )

    def last(self, user_id: str, n: int = 10) -> list[dict[str, Any]]:
        """Последние n вызовов пользователя, от новых к старым."""
        with connect(AUDIT_SCHEMA, self.db_path) as con:
            rows = con.execute("SELECT * FROM audit WHERE user_id = ? ORDER BY id DESC LIMIT ?", (user_id, n)).fetchall()
        return [dict(r) for r in rows]
