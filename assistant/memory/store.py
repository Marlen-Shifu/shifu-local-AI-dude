"""Память: SQLite + ChromaDB. ЗАГЛУШКА.

TODO (контрольная точка 2): эпизодическая и семантическая память, запись вида
id, user_id, level, type, text, created_at, source, sensitivity (low|high); эмбеддинги BAAI/bge-m3 локально.
"""
from __future__ import annotations


class NullMemory:
    """Память, которая ничего не хранит: агент работает, но фактов о пользователе не помнит."""

    async def search(self, user_id: str, query: str, k: int = 5) -> list[str]:
        return []

    async def save_dialog(self, user_id: str, query: str, answer: str) -> None:
        return None
