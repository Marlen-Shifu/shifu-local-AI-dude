"""Telegram-бот (aiogram 3): текстовые запросы, подтверждения кнопками, /start, /memory, /forget_all, /log.

Отвечает только пользователям из user.allowed_telegram_ids. Сообщения остальных молча пропускает,
а их id пишет в терминал: так владелец узнаёт свой id при первой настройке.
"""
from __future__ import annotations

import asyncio
import logging
import secrets
from collections import defaultdict
from typing import Any

from aiogram import Bot, Dispatcher, F, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message, TelegramObject
from aiogram.utils.chat_action import ChatActionSender

from core.agent import Agent, detect_language
from core.llm import LLMError
from core.security import AuditLog

log = logging.getLogger(__name__)

MAX_MESSAGE = 4096
CONFIRM_TIMEOUT_S = 120.0
MEMORY_TODO = "Память ещё не реализована (контрольная точка 2)."


def split_text(text: str, limit: int = MAX_MESSAGE) -> list[str]:
    """Делит длинный ответ по лимиту Telegram, по возможности по границе строки."""
    parts = []
    while len(text) > limit:
        cut = text.rfind("\n", 1, limit)
        cut = cut if cut > 0 else limit
        parts.append(text[:cut])
        text = text[cut:].lstrip("\n")
    return [*parts, text] if text else parts


class Confirmations:
    """Ожидающие подтверждения. Ключ случайный и одноразовый, ответ принимается только от того же пользователя."""

    def __init__(self) -> None:
        self._pending: dict[str, tuple[int, asyncio.Future[bool]]] = {}

    def open(self, user_id: int) -> tuple[str, asyncio.Future[bool]]:
        key = secrets.token_urlsafe(8)
        future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._pending[key] = (user_id, future)
        return key, future

    def resolve(self, key: str, user_id: int, answer: bool) -> bool:
        """False — вопрос устарел или задан другому пользователю."""
        owner, future = self._pending.get(key, (None, None))
        if future is None or owner != user_id or future.done():
            return False
        future.set_result(answer)
        return True

    def close(self, key: str) -> None:
        self._pending.pop(key, None)


def format_log(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "Журнал пуст."
    lines = []
    for r in rows:
        note = "" if r["confirmation"] == "not_required" else f", подтверждение: {r['confirmation']}"
        args = r["arguments"] if len(r["arguments"]) <= 150 else r["arguments"][:150] + "…"
        lines.append(f"{r['at'][5:16].replace('T', ' ')} {r['tool']} {args}\n  → {r['status']}{note}; {r['route']}")
    return "\n".join(lines)


class TelegramInterface:
    def __init__(self, bot: Bot, agent: Agent, audit: AuditLog, allowed_ids: list[int]):
        self.bot, self.agent, self.audit, self.allowed = bot, agent, audit, set(allowed_ids)
        self.confirmations = Confirmations()
        self._locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)
        self.dispatcher = Dispatcher()
        # проверка до всех обработчиков: и для сообщений, и для нажатий кнопок
        self.dispatcher.message.outer_middleware(self._only_allowed)
        self.dispatcher.callback_query.outer_middleware(self._only_allowed)
        router = Router()
        router.message.register(self.on_start, CommandStart())
        router.message.register(self.on_log, Command("log"))
        router.message.register(self.on_memory, Command("memory"))
        router.message.register(self.on_forget_all, Command("forget_all"))
        router.message.register(self.on_text, F.text)
        router.message.register(self.on_other)
        router.callback_query.register(self.on_button, F.data.startswith("cf:"))
        self.dispatcher.include_router(router)

    async def _only_allowed(self, handler, event: TelegramObject, data: dict[str, Any]):
        user = getattr(event, "from_user", None)
        message = event if isinstance(event, Message) else getattr(event, "message", None)
        chat = getattr(message, "chat", None)
        if user is None or user.id not in self.allowed:
            log.warning(
                "Сообщение от неразрешённого пользователя, Telegram id: %s. "
                "Если это вы, добавьте id в user.allowed_telegram_ids в config.yaml и перезапустите бота.",
                user.id if user else "?",
            )
            return None
        if chat is None or chat.type != "private":
            return None  # в группе ответы ассистента увидели бы посторонние
        return await handler(event, data)

    # ------------------------------------------------------------ команды

    async def on_start(self, message: Message) -> None:
        await message.answer(
            "Привет! Я помогу с покупками, напоминаниями и умным домом. Пишите по-русски или по-казахски.\n\n"
            "Например: «Добавь молоко в список покупок», «Напомни завтра в 9 позвонить в банк», "
            "«Выключи свет в спальне».\n\n/log — последние 10 действий"
        )

    async def on_log(self, message: Message) -> None:
        for part in split_text(format_log(self.audit.last(str(message.from_user.id), 10))):
            await message.answer(part)

    async def on_memory(self, message: Message) -> None:
        await message.answer(MEMORY_TODO)

    async def on_forget_all(self, message: Message) -> None:
        self.agent.forget_dialog(str(message.from_user.id))
        await message.answer(f"Текущий диалог забыт. {MEMORY_TODO}")

    async def on_other(self, message: Message) -> None:
        await message.answer("Пока понимаю только текст.")

    # ------------------------------------------------------------ запросы

    async def on_text(self, message: Message) -> None:
        user_id, chat_id = message.from_user.id, message.chat.id

        async def confirm(question: str) -> bool:
            return await self.ask(chat_id, user_id, question)

        async with self._locks[user_id]:  # запросы одного пользователя — по очереди
            try:
                async with ChatActionSender.typing(bot=self.bot, chat_id=chat_id):
                    result = await self.agent.run(str(user_id), message.text, confirm)
                answer = result.text
            except LLMError as e:
                log.error("Модель недоступна: %s", e)
                answer = "Локальная модель сейчас недоступна. Проверьте, запущен ли mlx_lm.server."
            except Exception:  # noqa: BLE001 — бот должен ответить при любом сбое
                log.exception("Сбой при обработке запроса")
                answer = "Что-то пошло не так, подробности в логе программы."
        for part in split_text(answer):
            await message.answer(part)

    async def ask(self, chat_id: int, user_id: int, question: str, timeout_s: float = CONFIRM_TIMEOUT_S) -> bool:
        """Вопрос с кнопками «Да» и «Нет». Без ответа за timeout_s считается отказом."""
        kk = detect_language(question) == "kk"
        key, future = self.confirmations.open(user_id)
        keyboard = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(text="Иә" if kk else "Да", callback_data=f"cf:{key}:1"),
                    InlineKeyboardButton(text="Жоқ" if kk else "Нет", callback_data=f"cf:{key}:0"),
                ]
            ]
        )
        try:
            sent = await self.bot.send_message(chat_id, question[:MAX_MESSAGE - 50], reply_markup=keyboard)
            try:
                answer, mark = await asyncio.wait_for(future, timeout_s), ""
            except TimeoutError:
                answer, mark = False, "⌛ Нет ответа, действие отменено"
        finally:
            self.confirmations.close(key)
        mark = mark or ("✅ Подтверждено" if answer else "❌ Отклонено")
        try:
            await self.bot.edit_message_text(
                f"{question[:MAX_MESSAGE - 50]}\n{mark}", chat_id=chat_id, message_id=sent.message_id
            )
        except TelegramAPIError:
            log.warning("Не удалось убрать кнопки подтверждения", exc_info=True)
        return answer

    async def on_button(self, query: CallbackQuery) -> None:
        _, key, value = query.data.split(":")
        accepted = self.confirmations.resolve(key, query.from_user.id, value == "1")
        await query.answer(None if accepted else "Вопрос уже неактуален")

    # ------------------------------------------------------------ напоминания и запуск

    async def send_reminder(self, text: str) -> bool:
        """Отправляет напоминание всем разрешённым пользователям."""
        delivered = False
        for user_id in self.allowed:
            try:
                for part in split_text(text):
                    await self.bot.send_message(user_id, part)
                delivered = True
            except TelegramAPIError as e:
                log.warning("Напоминание для %s не отправлено: %s", user_id, e)
        return delivered

    async def run(self) -> None:
        await self.dispatcher.start_polling(self.bot, allowed_updates=["message", "callback_query"])
