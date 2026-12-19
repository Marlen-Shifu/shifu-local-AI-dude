"""Smoke-тест с реальным mlx_lm.server. Пропускается, если сервер не запущен.

Запуск на Маке:  mlx_lm.server --model <ваша Qwen> --port 8080  ->  python -m pytest tests/test_mlx_smoke.py -v
"""
import asyncio

import pytest

from config import load_config
from core.llm import LLMError, make_local_client

pytestmark = pytest.mark.mlx

CFG = load_config()


def _models() -> list[str] | None:
    async def go():
        c = make_local_client(CFG, timeout_s=3.0)
        try:
            return await c.list_models()
        finally:
            await c.aclose()

    try:
        return asyncio.run(go())
    except LLMError:
        return None


MODELS = _models()
needs_server = pytest.mark.skipif(MODELS is None, reason=f"mlx_lm.server не запущен на {CFG.llm.base_url}")


@needs_server
async def test_server_answers():
    c = make_local_client(CFG)
    r = await c.chat([{"role": "user", "content": "Ответь одним словом: привет"}])
    await c.aclose()
    assert r.text.strip() and r.model


@needs_server
async def test_qwen_returns_tool_call():
    """Главная проверка точки 1: возвращает ли сервер вызов инструмента для Qwen.
    tool_calls_source покажет, как он пришёл: structured (поле tool_calls) или text (<tool_call> в тексте)."""
    c = make_local_client(CFG)
    r = await c.probe_tools()
    await c.aclose()
    print(f"\nмодель={r.model} источник={r.tool_calls_source} вызов={r.tool_calls[0]}")
    assert r.tool_calls[0].name == "add_items"
