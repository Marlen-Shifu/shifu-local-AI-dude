"""MCP-сервер «Покупки»: add_items, list_items, mark_bought, clear_list. Запуск: python -m services.shopping_srv"""
from __future__ import annotations

import sqlite3
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from services.common import connect, norm, now

SCHEMA = """
CREATE TABLE IF NOT EXISTS shopping (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    name_key TEXT NOT NULL,
    bought INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    bought_at TEXT
);
"""

mcp = MCPServer("shopping", log_level="WARNING")


def _open_items(con: sqlite3.Connection) -> list[sqlite3.Row]:
    return con.execute("SELECT * FROM shopping WHERE bought = 0 ORDER BY id").fetchall()


@mcp.tool()
def add_items(items: list[str]) -> dict[str, Any]:
    """Добавить товары в список покупок. Каждый товар — отдельный элемент, например ["рис", "морковь"].
    Количество можно указать в названии: "молоко 2 л"."""
    names = [" ".join(i.split()) for i in items if i.strip()]
    if not names:
        raise ToolError("Список товаров пуст")
    added, already = [], []
    with connect(SCHEMA) as con:
        keys = {r["name_key"] for r in _open_items(con)}
        for name in names:
            if norm(name) in keys:
                already.append(name)
                continue
            keys.add(norm(name))
            con.execute(
                "INSERT INTO shopping (name, name_key, created_at) VALUES (?, ?, ?)",
                (name, norm(name), now().isoformat()),
            )
            added.append(name)
    return {"added": added, "already_in_list": already}


@mcp.tool()
def list_items(include_bought: bool = False) -> dict[str, Any]:
    """Показать список покупок. include_bought=true — вместе с уже купленным."""
    with connect(SCHEMA) as con:
        rows = con.execute("SELECT * FROM shopping ORDER BY id").fetchall() if include_bought else _open_items(con)
    return {"items": [{"name": r["name"], "bought": bool(r["bought"])} for r in rows]}


@mcp.tool()
def mark_bought(items: list[str]) -> dict[str, Any]:
    """Отметить товары из списка купленными."""
    wanted = [i for i in items if i.strip()]
    if not wanted:
        raise ToolError("Не указаны товары")
    found: dict[int, str] = {}
    with connect(SCHEMA) as con:
        rows = _open_items(con)
        for item in wanted:
            key = norm(item)
            match = [r for r in rows if r["name_key"] == key] or [r for r in rows if key in r["name_key"]]
            if len(match) != 1:
                why = "подходит к нескольким товарам" if match else "нет в списке"
                raise ToolError(f"«{item}» {why}. Сейчас в списке: {', '.join(r['name'] for r in rows) or 'пусто'}")
            found[match[0]["id"]] = match[0]["name"]
        for row_id in found:
            con.execute("UPDATE shopping SET bought = 1, bought_at = ? WHERE id = ?", (now().isoformat(), row_id))
    return {"bought": list(found.values())}


@mcp.tool()
def clear_list() -> dict[str, Any]:
    """Полностью очистить список покупок. Необратимо."""
    with connect(SCHEMA) as con:
        deleted = con.execute("DELETE FROM shopping").rowcount
    return {"deleted": deleted}


if __name__ == "__main__":
    mcp.run()
