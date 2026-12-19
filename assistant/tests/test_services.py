import threading
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from config import BASE_DIR
from services import home_srv, reminders_srv, shopping_srv
from services.common import now
from services.reminders_srv import next_run
from tests.fake_ha import TOKEN, FakeHA

TZ = ZoneInfo("Asia/Almaty")


# ---------------------------------------------------------------- покупки


def test_shopping_lifecycle(db):
    assert shopping_srv.add_items(["Молоко", " рис "]) == {"added": ["Молоко", "рис"], "already_in_list": []}
    assert shopping_srv.add_items(["молоко"])["already_in_list"] == ["молоко"]
    assert shopping_srv.mark_bought(["МОЛОКО"]) == {"bought": ["Молоко"]}
    assert [i["name"] for i in shopping_srv.list_items()["items"]] == ["рис"]
    assert len(shopping_srv.list_items(include_bought=True)["items"]) == 2
    assert shopping_srv.clear_list() == {"deleted": 2}


def test_mark_bought_is_all_or_nothing_and_rejects_ambiguity(db):
    shopping_srv.add_items(["сыр твёрдый", "сыр мягкий", "хлеб"])
    for bad in ("сыр", "икра"):
        with pytest.raises(ToolError):
            shopping_srv.mark_bought(["хлеб", bad])
    assert len(shopping_srv.list_items()["items"]) == 3


# ---------------------------------------------------------------- напоминания


@pytest.mark.parametrize(
    "cron, after, expected",
    [
        ("0 9 * * *", "2026-01-31T10:00", "2026-02-01T09:00"),
        ("0 9 * * *", "2026-01-31T09:00", "2026-02-01T09:00"),  # строго после
        ("30 18 * * 1", "2026-12-20T00:00", "2026-12-21T18:30"),  # понедельник, а не вторник
        ("0 9 * * 0", "2026-12-21T00:00", "2026-12-27T09:00"),  # 0 и 7 — воскресенье
        ("0 9 * * 7", "2026-12-21T00:00", "2026-12-27T09:00"),
        ("0 9 * * 1-5", "2026-12-19T00:00", "2026-12-21T09:00"),
        ("0 9 L * *", "2026-02-01T00:00", "2026-02-28T09:00"),
        ("0 9 L-3 * *", "2026-01-28T09:00", "2026-02-25T09:00"),
        ("0 9 L-3 * *", "2026-12-28T09:00", "2027-01-28T09:00"),
        ("0 9 L 6 *", "2026-12-20T00:00", "2027-06-30T09:00"),
    ],
)
def test_next_run(cron, after, expected):
    got = next_run(cron, datetime.fromisoformat(after).replace(tzinfo=TZ), TZ)
    assert got == datetime.fromisoformat(expected).replace(tzinfo=TZ)


@pytest.mark.parametrize("cron", ["0 9 * *", "0 25 * * *", "0 9 30 2 *", "0 9 L * 1", "чушь * * * *"])
def test_next_run_rejects_bad_cron(cron):
    with pytest.raises(ValueError):
        next_run(cron, datetime(2026, 1, 1, tzinfo=TZ), TZ)


def test_reminder_add_list_cancel(db):
    when = (now() + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M")
    rem = reminders_srv.add_reminder("позвонить", when=when)
    assert rem["next_at"] == f"{when}:00+05:00"
    assert [r["id"] for r in reminders_srv.list_reminders()["reminders"]] == [rem["id"]]
    reminders_srv.cancel_reminder(rem["id"])
    assert reminders_srv.list_reminders()["reminders"] == []
    with pytest.raises(ToolError):
        reminders_srv.cancel_reminder(rem["id"])


@pytest.mark.parametrize(
    "kwargs", [{}, {"when": "2020-01-01T09:00"}, {"when": "завтра"}, {"when": "2099-01-01", "cron": "0 9 * * *"}]
)
def test_reminder_rejects_bad_time(db, kwargs):
    with pytest.raises(ToolError):
        reminders_srv.add_reminder("x", **kwargs)


# ---------------------------------------------------------------- дом


async def test_mock_home_keeps_state(db):
    r = await home_srv.call_service("light.bedroom", "turn_off")
    assert r["state"] == "off"
    assert (await home_srv.get_state("light.bedroom"))["state"] == "off"
    r = await home_srv.call_service("climate.bedroom", "climate.set_temperature", {"temperature": 21})
    assert r["attributes"]["temperature"] == 21


async def test_home_rejects_unknown_device_service_and_target_override(db):
    with pytest.raises(ToolError, match="light.bedroom"):  # в ошибке перечислены существующие
        await home_srv.call_service("light.bathroom", "turn_on")
    with pytest.raises(ToolError):
        await home_srv.call_service("light.bedroom", "explode")
    with pytest.raises(ToolError):
        await home_srv.call_service("climate.bedroom", "set_temperature", {"temperature": 99})
    with pytest.raises(ToolError):
        await home_srv.call_service("light.bedroom", "turn_on", {"entity_id": "lock.front_door"})
    assert (await home_srv.get_state("lock.front_door"))["state"] == "locked"


@pytest.fixture
def fake_ha():
    server = FakeHA()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


async def test_rest_home_over_http(fake_ha, monkeypatch):
    monkeypatch.setenv("HOME_MODE", "real")
    monkeypatch.setenv("HA_URL", fake_ha.url)
    monkeypatch.setenv("HA_TOKEN", TOKEN)
    assert len((await home_srv.list_devices("light"))["devices"]) == 3
    r = await home_srv.call_service("light.kitchen", "turn_on", {"brightness_pct": 30})
    assert r["state"] == "on"
    assert fake_ha.calls == [("light.turn_on", {"entity_id": "light.kitchen", "brightness_pct": 30})]

    monkeypatch.setenv("HA_TOKEN", "wrong")
    with pytest.raises(ToolError, match="401"):
        await home_srv.list_devices()


async def test_rest_home_unreachable():
    with pytest.raises(ToolError, match="недоступен"):
        await home_srv.RestHome("http://127.0.0.1:9", "t").states()


def test_mock_file_is_default():
    assert (BASE_DIR / "services/mock_home.json").exists()
