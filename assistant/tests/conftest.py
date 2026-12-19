from contextlib import asynccontextmanager

import pytest

import main
from config import load_config
from core.llm import ScriptedLLM


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """Конфиг по умолчанию с базой во временной папке; секреты из настоящего .env не читаются."""
    for k in ("TELEGRAM_TOKEN", "CLOUD_API_KEY", "HA_TOKEN", "ASSISTANT_CONFIG"):
        monkeypatch.setenv(k, "")
    c = load_config(tmp_path / "none.yaml", env_file=tmp_path / "none.env")
    c.storage.data_dir = tmp_path
    return c


@pytest.fixture
def db(cfg, monkeypatch):
    """База для прямого вызова функций сервисов, без подпроцесса."""
    monkeypatch.setenv("ASSISTANT_DB", str(cfg.storage.db_path))
    monkeypatch.setenv("ASSISTANT_TZ", cfg.user.timezone)
    return cfg.storage.db_path


@pytest.fixture
def scripted_agent(cfg):
    """Агент на заглушке LLM с настоящими MCP-серверами. Использовать через async with."""

    @asynccontextmanager
    async def make(local=(), cloud=None, labels=None):
        llm = ScriptedLLM(local, labels=labels)
        cloud_llm = ScriptedLLM(cloud, model="cloud", is_local=False) if cloud is not None else None
        async with main.open_agent(cfg, llm, cloud_llm) as agent:
            yield agent

    return make
