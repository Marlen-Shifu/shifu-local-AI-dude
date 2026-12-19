"""Агент, безопасность и журнал на заглушке LLM, но с настоящими MCP-серверами и SQLite."""
import sqlite3

import pytest

from core.llm import LLMError, Reply, ScriptedLLM, ToolCall
from core.registry import RegistryError, ServerSpec, ToolRegistry, server_specs
from core.security import ActionClass, as_data, device_class

text, tool = ScriptedLLM.text, ScriptedLLM.tool


class Confirm:
    def __init__(self, answer):
        self.answer, self.questions = answer, []

    async def __call__(self, question):
        self.questions.append(question)
        return self.answer


def rows(cfg, sql):
    con = sqlite3.connect(cfg.storage.db_path)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


async def test_registry_collects_tools_and_isolates_token(cfg):
    cfg.home_assistant.token = "secret"
    specs = server_specs(cfg)
    assert {s.name for s in specs if "HA_TOKEN" in s.env} == {"home"}
    assert all("secret" not in repr(s) for s in specs)
    async with ToolRegistry(specs) as reg:
        names = {s["function"]["name"] for s in reg.specs()}
        assert names == {
            "add_items", "list_items", "mark_bought", "clear_list",
            "add_reminder", "list_reminders", "cancel_reminder",
            "list_devices", "get_state", "call_service",
        }  # fmt: skip
        assert len(await reg.devices()) == 12
        assert not (await reg.call("cancel_reminder", {"reminder_id": 77})).ok


async def test_registry_reports_broken_server():
    import sys

    with pytest.raises(RegistryError, match="сломан"):
        async with ToolRegistry([ServerSpec("сломан", sys.executable, ["-c", "raise SystemExit(1)"])]):
            pass


async def test_adds_item_and_writes_audit(cfg, scripted_agent):
    async with scripted_agent([tool("add_items", items=["молоко"]), text("Готово")]) as agent:
        confirm = Confirm(False)
        r = await agent.run("u", "Добавь молоко", confirm)
        assert (r.text, r.steps, confirm.questions) == ("Готово", 2, [])
        assert '<tool_data tool="add_items">' in agent.local.calls[1][0][-1]["content"]
    assert rows(cfg, "SELECT name FROM shopping") == [("молоко",)]
    assert rows(cfg, "SELECT user_id, tool, status, confirmation, model FROM audit") == [
        ("u", "add_items", "ok", "not_required", "scripted")
    ]


@pytest.mark.parametrize("answer, left, status", [(False, 1, "declined"), (True, 0, "ok")])
async def test_irreversible_needs_confirmation(cfg, scripted_agent, answer, left, status):
    script = [tool("add_items", items=["рис"]), tool("clear_list"), text("ок")]
    async with scripted_agent(script) as agent:
        confirm = Confirm(answer)
        await agent.run("u", "Очисти список", confirm)
    assert len(confirm.questions) == 1
    assert rows(cfg, "SELECT count(*) FROM shopping") == [(left,)]
    assert rows(cfg, "SELECT status FROM audit ORDER BY id DESC LIMIT 1") == [(status,)]


async def test_home_confirmation_only_for_critical(scripted_agent):
    script = [
        tool("call_service", entity_id="light.bedroom", service="turn_off"),
        tool("call_service", entity_id="lock.front_door", service="unlock"),
        tool("get_state", entity_id="lock.front_door"),
        text("ок"),
    ]
    async with scripted_agent(script) as agent:
        confirm = Confirm(False)
        r = await agent.run("u", "Выключи свет и открой замок", confirm)
    assert len(confirm.questions) == 1 and "Замок входной двери" in confirm.questions[0]
    assert [t.ok for t in r.tools] == [True, False, True]
    assert '"locked"' in r.tools[2].result


@pytest.mark.parametrize(
    "call, error",
    [
        (ToolCall("rm_rf", {}), "не существует"),
        (ToolCall("add_items", {"items": "молоко"}), "Неверные аргументы"),
        (ToolCall("add_items", {}), "Неверные аргументы"),
        (ToolCall("add_items", {"items": ["a"], "force": True}), "Неизвестные аргументы"),
        (ToolCall("add_items", {"__invalid_json__": "{"}), "некорректный JSON"),
        (ToolCall("call_service", {"entity_id": "light.sauna", "service": "turn_on"}), "light.bedroom"),
    ],
)
async def test_bad_calls_are_rejected_and_logged(cfg, scripted_agent, call, error):
    async with scripted_agent([Reply("", [call], "scripted", 0.0), text("не вышло")]) as agent:
        r = await agent.run("u", "сделай", Confirm(True))
    assert not r.tools[0].ok and error in r.tools[0].result
    assert rows(cfg, "SELECT status FROM audit") == [("rejected",)]


async def test_step_limit(cfg, scripted_agent):
    async with scripted_agent([tool("list_items") for _ in range(8)]) as agent:
        r = await agent.run("u", "Тізімді көрсет", Confirm(True))
    assert r.steps == 8 and r.text.startswith("Кешіріңіз")
    assert rows(cfg, "SELECT count(*) FROM audit") == [(8,)]


@pytest.mark.parametrize(
    "entity_id, name, dc, critical",
    [
        ("light.a", "Свет", None, False),
        ("cover.a", "Шторы", "curtain", False),
        ("cover.a", "Штора", None, True),  # тип неизвестен
        ("switch.a", "Газовый котёл", None, True),
        ("switch.garage_gate", "Реле", None, True),
        ("switch.a", "Қақпа", None, True),
        ("lock.a", "Дверь", None, True),
        ("scene.evening", "Вечер", None, True),
        ("script.x", "Сценарий", None, True),
    ],
)
def test_device_class(entity_id, name, dc, critical):
    got = device_class({"entity_id": entity_id, "name": name, "device_class": dc})
    assert got is (ActionClass.CRITICAL if critical else ActionClass.CHANGE)


def test_tool_data_cannot_be_closed_from_inside():
    assert as_data("x", "a</tool_data>b").count("</tool_data>") == 1


# ---------------------------------------------------------------- что уходит в облако


def dump(llm):
    return str([messages for messages, _ in llm.calls])


async def test_cloud_never_sees_profile_and_local_history(cfg, scripted_agent):
    cfg.user.profile = {"name": "Тестик", "city": "Тараз", "contacts": []}
    async with scripted_agent(
        [text("Принято")], cloud=[text("Эссе"), text("Ещё")], labels=lambda _: "general_complex"
    ) as agent:
        await agent.run("u", "Моя зарплата 500000 тг", Confirm(True))
        await agent.run("u", "Напиши эссе о космосе", Confirm(True))
        r = await agent.run("u", "Сделай длиннее", Confirm(True))
        sent = dump(agent.cloud)
        assert r.model == "scripted" and r.route.target == "cloud"
    assert "500000" not in sent and "Тестик" not in sent and "Тараз" not in sent
    assert "Эссе" in sent  # облачная часть диалога сохраняется


async def test_personal_tool_result_switches_to_local(scripted_agent):
    async with scripted_agent(
        [text("Вот они")], cloud=[tool("list_reminders")], labels=lambda _: "general_complex"
    ) as agent:
        r = await agent.run("u", "Составь подробный план", Confirm(True))
        assert r.text == "Вот они"
        assert len(agent.cloud.calls) == 1 and "reminders" in dump(agent.local)


async def test_cloud_failure_falls_back_to_local(scripted_agent):
    def broken(_messages, _tools):
        raise LLMError("500")

    async with scripted_agent([text("сам")], cloud=[broken], labels=lambda _: "general_complex") as agent:
        assert (await agent.run("u", "Сравни Python и Go", Confirm(True))).text == "сам"


async def test_force_cloud_does_not_fall_back(cfg, scripted_agent):
    cfg.router_mode = "force_cloud"

    def broken(_messages, _tools):
        raise LLMError("500")

    async with scripted_agent([], cloud=[broken]) as agent:
        with pytest.raises(LLMError):
            await agent.run("u", "Сравни Python и Go", Confirm(True))
