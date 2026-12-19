"""Реестр инструментов: запускает MCP-серверы как подпроцессы (stdio) и собирает их инструменты.

    async with ToolRegistry(server_specs(cfg)) as registry:
        registry.specs()                          # описания в формате tools для LLM
        await registry.call("add_items", {...})   # ToolResult

Открывать и закрывать реестр нужно в одной и той же задаче asyncio (требование клиента MCP).
"""
from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from mcp import Client, StdioServerParameters

from config import BASE_DIR, Config
from core.llm import ToolSpec

log = logging.getLogger(__name__)


@dataclass
class ServerSpec:
    name: str
    command: str
    args: list[str]
    env: dict[str, str] = field(default_factory=dict, repr=False)  # может содержать HA_TOKEN
    cwd: str = str(BASE_DIR)


@dataclass
class ToolResult:
    ok: bool
    text: str
    data: Any = None


class RegistryError(RuntimeError):
    pass


def server_specs(cfg: Config) -> list[ServerSpec]:
    """Серверы из списка services в конфиге: строку убрали — сервис отключён."""
    common = {
        "ASSISTANT_DB": str(cfg.storage.db_path),
        "ASSISTANT_TZ": cfg.user.timezone,
        "PYTHONIOENCODING": "utf-8",
    }
    home = {
        "HOME_MODE": cfg.home_assistant.mode,
        "HOME_MOCK_FILE": str(cfg.home_assistant.mock_file),
        "HA_URL": cfg.home_assistant.url,
        "HA_TOKEN": cfg.home_assistant.token,
    }
    return [
        ServerSpec(
            name=name,
            command=sys.executable,
            args=["-m", f"services.{name}_srv"],
            env={**common, **(home if name == "home" else {})},  # токен HA видит только сервер дома
        )
        for name in cfg.services
    ]


class ToolRegistry:
    def __init__(self, servers: list[ServerSpec], timeout_s: float = 30.0):
        self._servers = servers
        self._timeout = timeout_s
        self._stack = AsyncExitStack()
        self._clients: dict[str, Client] = {}  # инструмент -> клиент его сервера
        self._specs: dict[str, ToolSpec] = {}

    async def __aenter__(self) -> ToolRegistry:
        try:
            for server in self._servers:
                await self._start(server)
        except BaseException:
            await self._stack.aclose()
            raise
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()

    async def _start(self, server: ServerSpec) -> None:
        params = StdioServerParameters(
            command=server.command,
            args=server.args,
            env={"PATH": os.environ.get("PATH", ""), **server.env},
            cwd=server.cwd,
        )
        try:
            client = await self._stack.enter_async_context(Client(params, read_timeout_seconds=self._timeout))
            tools = (await client.list_tools()).tools
        except Exception as e:
            raise RegistryError(f"MCP-сервер «{server.name}» не запустился: {e!r}") from e
        for tool in tools:
            if tool.name in self._specs:
                raise RegistryError(f"Инструмент {tool.name} объявлен в двух серверах")
            self._clients[tool.name] = client
            self._specs[tool.name] = {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.input_schema,
                },
            }
        log.info("MCP-сервер %s: %s", server.name, ", ".join(t.name for t in tools))

    def specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def schema(self, name: str) -> dict[str, Any] | None:
        """JSON Schema аргументов или None, если инструмента нет."""
        spec = self._specs.get(name)
        return spec["function"]["parameters"] if spec else None

    async def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Вызов без проверок: их делает core/security.py. Сбой сервера возвращается как ошибка инструмента."""
        client = self._clients.get(name)
        if client is None:
            return ToolResult(False, f"Инструмента {name} нет")
        try:
            res = await client.call_tool(name, arguments)
        except Exception as e:  # noqa: BLE001 — сбой одного сервиса не должен ронять агента
            log.exception("Сбой инструмента %s", name)
            return ToolResult(False, f"Сбой сервиса: {e}")
        if res.structured_content is not None and not res.is_error:
            return ToolResult(True, json.dumps(res.structured_content, ensure_ascii=False), res.structured_content)
        text = "\n".join(c.text for c in res.content if getattr(c, "text", None))
        return ToolResult(not res.is_error, text)

    async def devices(self) -> list[dict[str, Any]]:
        """Устройства умного дома: [{entity_id, name, state, device_class?}]. Пусто, если сервис отключён."""
        if "list_devices" not in self._clients:
            return []
        res = await self.call("list_devices", {})
        if not res.ok:
            raise RegistryError(f"Не удалось получить список устройств: {res.text}")
        return res.data["devices"]
