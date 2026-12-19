"""Точка входа.

    python main.py --check   # проверка: конфиг, mlx_lm.server, вызов инструментов, облако
    python main.py           # бот + веб + планировщик (появится на этапе 5)
"""
from __future__ import annotations

import argparse
import asyncio
import sys

from config import load_config
from core.llm import LLMError, ToolsNotSupportedError, make_cloud_client, make_local_client


async def check() -> int:
    cfg = load_config()
    print(f"Конфиг: {cfg.source or 'значения по умолчанию (config.yaml не найден)'}")
    print(f"Режим маршрутизатора: {cfg.router_mode}; часовой пояс: {cfg.user.timezone}")
    print(f"Сервисы: {', '.join(cfg.services)}; Home Assistant: {cfg.home_assistant.mode}")

    ok = True
    client = make_local_client(cfg)
    try:
        models = await client.list_models()
        print(f"mlx_lm.server ({cfg.llm.base_url}): {len(models)} моделей")
        for m in models:
            print(f"  - {m}")
        if cfg.llm.local_model not in models:
            print(f"  ! модели {cfg.llm.local_model} нет в списке сервера (сервер может загрузить её по запросу)")
        reply = await client.probe_tools()
        print(f"Вызов инструментов: работает ({reply.tool_calls_source}), модель ответила: {reply.model}")
    except ToolsNotSupportedError as e:
        print(f"Вызов инструментов НЕ работает: {e}")
        ok = False
    except LLMError as e:
        print(f"mlx_lm.server недоступен: {e}")
        print(f"  запустите: mlx_lm.server --model {cfg.llm.local_model} --port 8080")
        ok = False
    finally:
        await client.aclose()

    cloud = make_cloud_client(cfg)
    print(f"Облако: {'настроено, модель ' + cfg.cloud.model if cloud else 'не настроено (всё пойдёт локально)'}")
    if cloud:
        await cloud.aclose()
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Персональный ИИ-ассистент")
    ap.add_argument("--check", action="store_true", help="проверить окружение и выйти")
    args = ap.parse_args()
    if args.check:
        return asyncio.run(check())
    print("Запуск бота и веб-интерфейса появится на этапе 5. Сейчас доступно: python main.py --check")
    return 0


if __name__ == "__main__":
    sys.exit(main())
