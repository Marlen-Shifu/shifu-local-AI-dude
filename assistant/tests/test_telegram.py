"""Бот без сети: события подаются в диспетчер, исходящие запросы к Telegram перехватываются."""
import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.methods import AnswerCallbackQuery, EditMessageText, SendMessage
from aiogram.types import Chat, Message, Update

from core.security import AuditLog
from interface.reminder_delivery import deliver_due
from interface.telegram_bot import TelegramInterface, split_text
from services import reminders_srv
from services.common import now

TZ = ZoneInfo("Asia/Almaty")
OWNER, STRANGER = 1, 2


class FakeSession(BaseSession):
    def __init__(self):
        super().__init__()
        self.sent = []

    async def make_request(self, bot, method, timeout=None):
        self.sent.append(method)
        if isinstance(method, SendMessage):
            return Message(message_id=len(self.sent), date=datetime.now(TZ), chat=Chat(id=1, type="private"))
        return True

    async def close(self):
        pass

    async def stream_content(self, *args, **kwargs):
        yield b""

    def of(self, kind):
        return [m for m in self.sent if isinstance(m, kind)]


class FakeAgent:
    """Отвечает эхом; на слово «опасно» спрашивает подтверждение."""

    def __init__(self):
        self.seen = []

    async def run(self, user_id, text, confirm):
        self.seen.append((user_id, text))
        if text == "сбой":
            raise RuntimeError("секретные подробности")
        if text == "опасно":
            return SimpleNamespace(text="сделано" if await confirm("Открыть замок?") else "отменено")
        return SimpleNamespace(text=f"эхо {text}")

    def forget_dialog(self, user_id):
        pass


def make(cfg, allowed=(OWNER,)):
    session = FakeSession()
    bot = Bot("42:TEST", session=session)
    return TelegramInterface(bot, FakeAgent(), AuditLog(cfg.storage.db_path, TZ), list(allowed)), session


def user(uid):
    return {"id": uid, "is_bot": False, "first_name": "x"}


def message(text, uid=OWNER, chat="private"):
    return {"message_id": 1, "date": 0, "text": text, "from": user(uid), "chat": {"id": uid, "type": chat}}


async def feed(tg, **event):
    await tg.dispatcher.feed_update(tg.bot, Update.model_validate({"update_id": 1, **event}))


async def test_answers_owner_only(cfg, caplog):
    tg, session = make(cfg)
    await feed(tg, message=message("привет"))
    assert [m.text for m in session.of(SendMessage)] == ["эхо привет"]
    session.sent.clear()
    await feed(tg, message=message("привет", STRANGER))
    await feed(tg, message=message("/log", STRANGER))
    await feed(tg, message=message("привет", OWNER, chat="group"))
    assert session.sent == [] and len(tg.agent.seen) == 1
    assert str(STRANGER) in caplog.text  # владелец узнаёт id из терминала


async def test_commands_and_error(cfg):
    tg, session = make(cfg)
    for cmd in ("/start", "/log", "/memory", "/forget_all", "сбой"):
        await feed(tg, message=message(cmd))
    texts = [m.text for m in session.of(SendMessage)]
    assert len(texts) == 5 and texts[1] == "Журнал пуст."
    assert "секретные" not in texts[4]


async def press(tg, data, uid=OWNER):
    query = {"id": "1", "from": user(uid), "chat_instance": "c", "data": data, "message": message("?", uid)}
    await feed(tg, callback_query=query)


async def wait_question(session):
    for _ in range(200):
        for m in session.of(SendMessage):
            if m.reply_markup:
                return [b.callback_data for b in m.reply_markup.inline_keyboard[0]]
        await asyncio.sleep(0.005)
    raise AssertionError("вопрос не отправлен")


async def test_confirmation_buttons(cfg):
    for index, expected in ((0, "сделано"), (1, "отменено")):
        tg, session = make(cfg, allowed=(OWNER, STRANGER))
        task = asyncio.create_task(feed(tg, message=message("опасно")))
        buttons = await wait_question(session)
        await press(tg, buttons[0], STRANGER)  # чужое нажатие не считается
        assert session.of(AnswerCallbackQuery)[-1].text
        await press(tg, buttons[index])
        await asyncio.wait_for(task, 5)
        assert session.of(SendMessage)[-1].text == expected
        assert len(session.of(EditMessageText)) == 1
        await press(tg, buttons[0])  # повторное нажатие
        assert session.of(AnswerCallbackQuery)[-1].text


async def test_no_answer_means_no(cfg):
    tg, session = make(cfg)
    assert await tg.ask(OWNER, OWNER, "Открыть?", timeout_s=0.01) is False
    assert "отменено" in session.of(EditMessageText)[0].text


def test_split_text():
    assert split_text("") == []
    assert split_text("аб\nвг", 4) == ["аб", "вг"]
    assert split_text("а" * 9, 4) == ["аааа", "аааа", "а"]


async def test_reminder_delivery(db):
    once = reminders_srv.add_reminder("разовое", when=(now() + timedelta(hours=1)).isoformat())
    daily = reminders_srv.add_reminder("ежедневное", cron="0 9 * * *")
    sent = []

    async def offline(_text):
        return False

    async def send(text):
        sent.append(text)
        return True

    later = now() + timedelta(days=3)
    assert await deliver_due(db, TZ, send) == 0
    assert await deliver_due(db, TZ, offline, later) == 0  # не доставлено — остаётся в очереди
    assert await deliver_due(db, TZ, send, later) == 2
    assert await deliver_due(db, TZ, send, later) == 0  # повторов нет, пропущенные дни слиты в один
    assert sorted(sent) == ["⏰ ежедневное", "⏰ разовое"]
    active = reminders_srv.list_reminders()["reminders"]
    assert [r["id"] for r in active] == [daily["id"]] and once["id"] != daily["id"]
    assert datetime.fromisoformat(active[0]["next_at"]) > later
