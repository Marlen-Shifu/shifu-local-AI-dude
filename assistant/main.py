"""Точка входа.

    python main.py                                        # Telegram-бот и доставка напоминаний
    python main.py --ask "Добавь молоко в список покупок"  # один запрос из терминала
    python main.py --check                                # проверка: конфиг, mlx_lm.server, инструменты, облако
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from zoneinfo import ZoneInfo

from config import Config, load_config
from core.agent import Agent
from core.llm import LLMClient, LLMError, ToolsNotSupportedError, make_cloud_client, make_local_client
from core.registry import RegistryError, ToolRegistry, server_specs
from core.router import Router
from core.security import AuditLog, Security

log = logging.getLogger("assistant")


@asynccontextmanager
async def open_agent(
    cfg: Config, local: LLMClient | None = None, cloud: LLMClient | None = None
) -> AsyncIterator[Agent]:
    """Собирает агента из конфига. local и cloud можно подменить (тесты, эксперимент)."""
    tz = ZoneInfo(cfg.user.timezone)
    local = local or make_local_client(cfg)
    cloud = cloud or make_cloud_client(cfg)
    classifier = local if cfg.llm.classifier == cfg.llm.local_model else make_local_client(cfg, cfg.llm.classifier)
    try:
        async with ToolRegistry(server_specs(cfg)) as registry:
            try:
                devices = [d["name"] for d in await registry.devices()]
            except RegistryError as e:
                log.warning("%s. Маршрутизатор узнаёт устройства только по общим словам.", e)
                devices = []
            profile = cfg.user.profile
            router = Router(
                cfg.router_mode,
                classifier,
                cloud_enabled=cloud is not None,
                contacts=[*(profile.get("contacts") or []), profile.get("name") or ""],
                devices=devices,
            )
            yield Agent(
                registry=registry,
                security=Security(registry, cfg.max_steps),
                audit=AuditLog(cfg.storage.db_path, tz),
                router=router,
                local=local,
                cloud=cloud,
                profile=profile,
                tz=tz,
                default_language=cfg.user.language,
            )
    finally:
        for client in {id(c): c for c in (local, cloud, classifier) if c}.values():
            await client.aclose()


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

    try:
        async with ToolRegistry(server_specs(cfg)) as registry:
            print(f"Инструменты: {', '.join(s['function']['name'] for s in registry.specs())}")
            if "home" in cfg.services:
                print(f"Устройств умного дома: {len(await registry.devices())}")
    except RegistryError as e:
        print(f"Сервисы: {e}")
        ok = False

    cloud = make_cloud_client(cfg)
    print(f"Облако: {'настроено, модель ' + cfg.cloud.model if cloud else 'не настроено (всё пойдёт локально)'}")
    if cloud:
        await cloud.aclose()
    telegram = "токен задан" if cfg.telegram_token else "нет TELEGRAM_TOKEN в .env"
    print(f"Telegram: {telegram}, разрешённых пользователей: {len(cfg.user.allowed_telegram_ids)}")
    return 0 if ok else 1


async def confirm_in_terminal(question: str) -> bool:
    if not sys.stdin.isatty():
        print(f"{question} -> нет (подтвердить некому: запуск не из терминала)")
        return False
    answer = await asyncio.to_thread(input, f"{question} [да/нет] ")
    return answer.strip().lower() in ("да", "д", "иә", "y", "yes")


async def ask(text: str) -> int:
    cfg = load_config()
    try:
        async with open_agent(cfg) as agent:
            result = await agent.run("cli", text, confirm_in_terminal)
    except (LLMError, RegistryError) as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1
    print(f"[{result.route}; модель {result.model}; шагов {result.steps}]")
    for t in result.tools:
        print(f"  {'ok' if t.ok else 'ошибка'}: {t.call.name}({t.call.arguments}) -> {t.result}")
    print(result.text)
    return 0


async def serve() -> int:
    from aiogram import Bot
    from aiogram.exceptions import TelegramUnauthorizedError

    from interface.reminder_delivery import make_scheduler
    from interface.telegram_bot import TelegramInterface

    cfg = load_config()
    if not cfg.telegram_token:
        print("Не задан TELEGRAM_TOKEN: получите токен у @BotFather и впишите в assistant/.env", file=sys.stderr)
        return 1
    if not cfg.user.allowed_telegram_ids:
        print("user.allowed_telegram_ids пуст. Напишите боту любое сообщение: ваш id появится здесь, "
              "впишите его в config.yaml и перезапустите.")  # fmt: skip
    async with Bot(cfg.telegram_token) as bot:
        try:
            me = await bot.get_me()
        except TelegramUnauthorizedError:
            print("Telegram отклонил TELEGRAM_TOKEN: проверьте assistant/.env", file=sys.stderr)
            return 1
        try:
            async with open_agent(cfg) as agent:
                telegram = TelegramInterface(bot, agent, agent.audit, cfg.user.allowed_telegram_ids)
                scheduler = make_scheduler(
                    cfg.storage.db_path, ZoneInfo(cfg.user.timezone), telegram.send_reminder
                )
                scheduler.start()
                print(f"Бот @{me.username} запущен. Остановить: Ctrl+C")
                try:
                    await telegram.run()
                finally:
                    scheduler.shutdown(wait=False)
        except RegistryError as e:
            print(f"Ошибка: {e}", file=sys.stderr)
            return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Персональный ИИ-ассистент")
    ap.add_argument("--check", action="store_true", help="проверить окружение и выйти")
    ap.add_argument("--ask", metavar="ТЕКСТ", help="выполнить один запрос и выйти")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.check:
        return asyncio.run(check())
    if args.ask:
        return asyncio.run(ask(args.ask))
    return asyncio.run(serve())


if __name__ == "__main__":
    sys.exit(main())
