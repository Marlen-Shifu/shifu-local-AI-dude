"""MCP-сервер «Умный дом»: list_devices, get_state, call_service. Запуск: python -m services.home_srv

Два режима (HOME_MODE):
  mock — фиктивный дом из mock_home.json; изменённое состояние хранится в SQLite (таблица mock_home);
  real — Home Assistant REST API: /api/states и /api/services/<domain>/<service>.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from services.common import connect

SCHEMA = """
CREATE TABLE IF NOT EXISTS mock_home (
    entity_id TEXT PRIMARY KEY,
    position INTEGER NOT NULL,
    entity TEXT NOT NULL
);
"""

# Устройство задаётся только параметром entity_id. Иначе через data можно было бы указать другое
# устройство (например, замок) в обход проверки и подтверждения.
TARGET_KEYS = {"entity_id", "device_id", "area_id", "floor_id", "label_id", "target"}

mcp = MCPServer("home", log_level="WARNING")


# ---------------------------------------------------------------- фиктивный дом

_STATES = {
    ("light", "turn_on"): "on",
    ("light", "turn_off"): "off",
    ("switch", "turn_on"): "on",
    ("switch", "turn_off"): "off",
    ("media_player", "turn_on"): "on",
    ("media_player", "turn_off"): "off",
    ("climate", "turn_on"): "heat",
    ("climate", "turn_off"): "off",
    ("cover", "open_cover"): "open",
    ("cover", "close_cover"): "closed",
    ("lock", "lock"): "locked",
    ("lock", "unlock"): "unlocked",
    ("alarm_control_panel", "alarm_arm_home"): "armed_home",
    ("alarm_control_panel", "alarm_arm_away"): "armed_away",
    ("alarm_control_panel", "alarm_disarm"): "disarmed",
    ("valve", "open_valve"): "open",
    ("valve", "close_valve"): "closed",
}


def _number(data: dict[str, Any], key: str, low: float, high: float) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{key}: нужно число от {low} до {high}")
    return value


def apply_service(entity: dict[str, Any], service: str, data: dict[str, Any]) -> dict[str, Any]:
    """Новое состояние фиктивного устройства. ValueError — сервис или параметры не поддерживаются."""
    domain = entity["entity_id"].split(".")[0]
    attrs = dict(entity["attributes"])
    state = entity["state"]
    allowed: set[str] = set()
    if domain in ("light", "switch", "media_player") and service == "toggle":
        service = "turn_off" if state == "on" else "turn_on"
    if domain == "climate" and service == "set_temperature":
        allowed = {"temperature"}
        attrs["temperature"] = _number(data, "temperature", attrs.get("min_temp", 7), attrs.get("max_temp", 35))
    elif domain == "climate" and service == "set_hvac_mode":
        allowed = {"hvac_mode"}
        state = data.get("hvac_mode")
        if state not in ("off", "heat", "cool", "auto"):
            raise ValueError("hvac_mode: off, heat, cool или auto")
    elif (domain, service) in _STATES:
        state = _STATES[domain, service]
        if domain == "light" and service == "turn_on":
            allowed = {"brightness_pct"}
            pct = _number(data, "brightness_pct", 0, 100) if "brightness_pct" in data else 100
            attrs["brightness"] = round(255 * pct / 100)
            state = "on" if pct else "off"
        if state == "off":
            attrs.pop("brightness", None)
    else:
        names = sorted(s for d, s in _STATES if d == domain)
        raise ValueError(f"сервис {domain}.{service} не поддерживается; доступны: {', '.join(names) or 'нет'}")
    extra = set(data) - allowed
    if extra:
        raise ValueError(f"неизвестные параметры: {', '.join(sorted(extra))}")
    return {**entity, "state": state, "attributes": attrs}


class MockHome:
    def __init__(self, mock_file: str | Path, db: str | Path | None = None):
        self.mock_file, self.db = Path(mock_file), db

    def _seed(self, con: sqlite3.Connection) -> None:
        if con.execute("SELECT 1 FROM mock_home LIMIT 1").fetchone():
            return
        for i, e in enumerate(json.loads(self.mock_file.read_text(encoding="utf-8"))):
            # OR IGNORE: основной процесс и сервер могут заполнять таблицу одновременно
            con.execute(
                "INSERT OR IGNORE INTO mock_home VALUES (?, ?, ?)",
                (e["entity_id"], i, json.dumps(e, ensure_ascii=False)),
            )

    async def states(self) -> list[dict[str, Any]]:
        with connect(SCHEMA, self.db) as con:
            self._seed(con)
            return [json.loads(r["entity"]) for r in con.execute("SELECT entity FROM mock_home ORDER BY position")]

    async def call(self, domain: str, service: str, entity_id: str, data: dict[str, Any]) -> None:
        entity = next(e for e in await self.states() if e["entity_id"] == entity_id)
        try:
            new = apply_service(entity, service, data)
        except ValueError as e:
            raise ToolError(str(e)) from e
        with connect(SCHEMA, self.db) as con:
            con.execute(
                "UPDATE mock_home SET entity = ? WHERE entity_id = ?",
                (json.dumps(new, ensure_ascii=False), entity_id),
            )


# ---------------------------------------------------------------- настоящий Home Assistant


class RestHome:
    def __init__(self, url: str, token: str):
        self.url, self.token = url.rstrip("/"), token

    async def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        if not self.token:
            raise ToolError("Не задан HA_TOKEN в .env")
        try:
            async with httpx.AsyncClient(
                base_url=self.url, timeout=15, headers={"Authorization": f"Bearer {self.token}"}
            ) as client:
                resp = await client.request(method, path, json=body)
        except httpx.HTTPError as e:
            raise ToolError(f"Home Assistant недоступен ({self.url}): {type(e).__name__}") from e
        if resp.status_code == 401:
            raise ToolError("Home Assistant отклонил токен (401): проверьте HA_TOKEN")
        if resp.status_code not in (200, 201):
            raise ToolError(f"Home Assistant вернул {resp.status_code}: {resp.text[:200]}")
        return resp.json()

    async def states(self) -> list[dict[str, Any]]:
        return await self._request("GET", "/api/states")

    async def call(self, domain: str, service: str, entity_id: str, data: dict[str, Any]) -> None:
        await self._request("POST", f"/api/services/{domain}/{service}", {**data, "entity_id": entity_id})


def backend() -> MockHome | RestHome:
    if os.environ.get("HOME_MODE", "mock") == "real":
        return RestHome(os.environ.get("HA_URL", ""), os.environ.get("HA_TOKEN", ""))
    return MockHome(os.environ.get("HOME_MOCK_FILE") or Path(__file__).with_name("mock_home.json"))


# ---------------------------------------------------------------- инструменты


async def _find(home: MockHome | RestHome, entity_id: str) -> dict[str, Any]:
    states = await home.states()
    for e in states:
        if e["entity_id"] == entity_id:
            return e
    known = ", ".join(e["entity_id"] for e in states[:50])
    raise ToolError(f"Устройства {entity_id} нет. Существующие: {known}")


@mcp.tool()
async def list_devices(domain: str | None = None) -> dict[str, Any]:
    """Список устройств умного дома: настоящие entity_id, названия и состояния.
    domain — необязательный фильтр: light, switch, climate, cover, lock и т. д."""
    out = []
    for e in await backend().states():
        attrs = e.get("attributes", {})
        if domain and e["entity_id"].split(".")[0] != domain:
            continue
        item = {"entity_id": e["entity_id"], "name": attrs.get("friendly_name", e["entity_id"]), "state": e["state"]}
        if attrs.get("device_class"):
            item["device_class"] = attrs["device_class"]
        out.append(item)
    return {"devices": out}


@mcp.tool()
async def get_state(entity_id: str) -> dict[str, Any]:
    """Состояние и свойства одного устройства по entity_id из list_devices."""
    e = await _find(backend(), entity_id)
    return {"entity_id": e["entity_id"], "state": e["state"], "attributes": e.get("attributes", {})}


@mcp.tool()
async def call_service(entity_id: str, service: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    """Управлять устройством. entity_id бери только из list_devices, не придумывай.
    service: turn_on, turn_off (light, switch, media_player, climate), set_temperature (climate),
    open_cover, close_cover (cover), lock, unlock (lock), alarm_arm_away, alarm_disarm, open_valve, close_valve.
    data — параметры, например {"brightness_pct": 30} или {"temperature": 22}."""
    data = data or {}
    bad = TARGET_KEYS & set(data)
    if bad:
        raise ToolError(f"В data нельзя передавать {', '.join(sorted(bad))}: устройство задаётся параметром entity_id")
    home = backend()
    domain = (await _find(home, entity_id))["entity_id"].split(".")[0]
    service = service.removeprefix(f"{domain}.")
    if not re.fullmatch(r"[a-z0-9_]+", service):
        raise ToolError(f"Неверное имя сервиса: {service!r}")
    await home.call(domain, service, entity_id, data)
    e = await _find(home, entity_id)
    return {
        "entity_id": entity_id,
        "service": f"{domain}.{service}",
        "state": e["state"],
        "attributes": e.get("attributes", {}),
    }


if __name__ == "__main__":
    mcp.run()
