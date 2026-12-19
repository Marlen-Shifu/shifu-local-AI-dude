import json

import httpx
import pytest

from core.llm import (
    CloudClient,
    LLMError,
    LocalClient,
    ScriptedLLM,
    ToolCall,
    ToolsNotSupportedError,
    parse_text_tool_calls,
    pick_label,
    strip_thinking,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add_items",
            "description": "Добавить товары",
            "parameters": {"type": "object", "properties": {"items": {"type": "array"}}},
        },
    }
]


def cloud_reply(message, model="gpt-x-2026"):
    return httpx.Response(200, json={"model": model, "choices": [{"message": message}]})


def transport(handler, log=None):
    def wrapped(request: httpx.Request):
        if log is not None:
            log.append(request)
        return handler(request)

    return httpx.MockTransport(wrapped)


async def test_retry_once_on_network_error_then_success():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("refused", request=req)
        return cloud_reply({"content": "привет"}, model="m")

    c = LocalClient("http://localhost:8080/v1", "m", transport=transport(handler))
    r = await c.chat([{"role": "user", "content": "x"}])
    assert r.text == "привет" and calls["n"] == 2


async def test_retry_only_once():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        raise httpx.ReadTimeout("slow", request=req)

    c = LocalClient("http://localhost:8080/v1", "m", transport=transport(handler))
    with pytest.raises(LLMError, match="недоступен"):
        await c.chat([{"role": "user", "content": "x"}])
    assert calls["n"] == 2


# ---------------------------------------------------------------- облако


async def test_cloud_parses_tool_calls_and_sends_auth():
    sent = []

    def handler(req):
        return cloud_reply(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "add_items", "arguments": '{"items": ["рис"]}'},
                    }
                ],
            }
        )

    c = CloudClient("https://api.example.com/v1", "sk-1", "gpt-x", transport=transport(handler, sent))
    r = await c.chat([{"role": "user", "content": "x"}], TOOLS)
    assert r.model == "gpt-x-2026"  # фактически ответившая модель, а не запрошенная
    assert r.text == ""
    assert r.tool_calls == [ToolCall("add_items", {"items": ["рис"]}, id="call_1")]
    assert sent[0].url.path == "/v1/chat/completions"
    assert sent[0].headers["authorization"] == "Bearer sk-1"


async def test_cloud_history_format():
    sent = []
    c = CloudClient(
        "https://api.example.com/v1", "k", "m", transport=transport(lambda r: cloud_reply({"content": "ok"}), sent)
    )
    tc = ToolCall("add_items", {"items": ["рис"]}, id="call_7")
    await c.chat(
        [
            {"role": "assistant", "content": "", "tool_calls": [tc]},
            {"role": "tool", "content": "done", "tool_call_id": "call_7", "name": "add_items"},
        ]
    )
    msgs = json.loads(sent[0].content)["messages"]
    assert msgs[0]["tool_calls"][0]["function"]["arguments"] == '{"items": ["рис"]}'
    assert msgs[1] == {"role": "tool", "tool_call_id": "call_7", "name": "add_items", "content": "done"}


async def test_cloud_invalid_json_arguments_are_not_silently_fixed():
    def handler(req):
        return cloud_reply({"tool_calls": [{"id": "c", "function": {"name": "add_items", "arguments": "{items: рис"}}]})

    c = CloudClient("https://x/v1", "k", "m", transport=transport(handler))
    r = await c.chat([{"role": "user", "content": "x"}], TOOLS)
    assert r.tool_calls[0].arguments == {"__invalid_json__": "{items: рис"}


async def test_cloud_tools_not_supported():
    def handler(req):
        return httpx.Response(400, json={"error": {"message": "This model does not support tools"}})

    c = CloudClient("https://x/v1", "k", "m", transport=transport(handler))
    with pytest.raises(ToolsNotSupportedError):
        await c.chat([{"role": "user", "content": "x"}], TOOLS)


async def test_cloud_http_error():
    c = CloudClient("https://x/v1", "k", "m", transport=transport(lambda r: httpx.Response(401, json={"error": "bad key"})))
    with pytest.raises(LLMError, match="401"):
        await c.chat([{"role": "user", "content": "x"}])


QWEN = "mlx-community/Qwen2.5-7B-Instruct-4bit"


async def test_local_mlx_structured_tool_calls_and_template_kwargs():
    """Формат mlx-lm 0.32.2: tool_calls с arguments-строкой; chat_template_kwargs уходит в тело запроса."""
    sent = []

    def handler(req):
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [{"id": QWEN}]})
        return cloud_reply(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"function": {"name": "add_items", "arguments": '{"items": ["молоко"]}'}, "type": "function", "id": "u1"}
                ],
            },
            model=QWEN,
        )

    c = LocalClient("http://localhost:8080/v1", QWEN, extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                    transport=transport(handler, sent))
    assert await c.list_models() == [QWEN]
    r = await c.chat([{"role": "user", "content": "x"}], TOOLS)
    assert r.tool_calls == [ToolCall("add_items", {"items": ["молоко"]}, id="u1")]
    assert r.tool_calls_source == "structured" and r.model == QWEN
    body = json.loads(sent[1].content)
    assert body["chat_template_kwargs"] == {"enable_thinking": False} and body["stream"] is False
    assert all("authorization" not in q.headers for q in sent)  # локальному серверу ключ не нужен
    assert c.is_local and not CloudClient("https://x/v1", "k", "m").is_local


async def test_local_falls_back_to_text_tool_calls():
    """Если сервер оставил вызов текстом (старая версия mlx-lm), клиент разбирает <tool_call> сам."""
    def handler(req):
        return cloud_reply({"content": 'Сейчас добавлю.\n<tool_call>\n{"name": "add_items", "arguments": {"items": ["рис"]}}\n</tool_call>'})

    c = LocalClient("http://localhost:8080/v1", "m", transport=transport(handler))
    r = await c.chat([{"role": "user", "content": "x"}], TOOLS)
    assert r.tool_calls_source == "text"
    assert r.tool_calls[0].name == "add_items" and r.tool_calls[0].arguments == {"items": ["рис"]}
    assert r.text == "Сейчас добавлю."


async def test_no_text_parsing_without_tools():
    c = LocalClient("http://localhost:8080/v1", "m",
                    transport=transport(lambda r: cloud_reply({"content": "<tool_call>{}</tool_call>"})))
    r = await c.chat([{"role": "user", "content": "x"}])
    assert r.tool_calls == []


async def test_thinking_is_stripped():
    c = LocalClient("http://localhost:8080/v1", "m",
                    transport=transport(lambda r: cloud_reply({"content": "<think>хм</think>\nГотово"})))
    assert (await c.chat([{"role": "user", "content": "x"}])).text == "Готово"


async def test_probe_tools_reports_missing_support():
    c = LocalClient("http://localhost:8080/v1", "m",
                    transport=transport(lambda r: cloud_reply({"content": "Хорошо, молоко добавлено!"})))
    with pytest.raises(ToolsNotSupportedError, match="add_items"):
        await c.probe_tools()


async def test_server_down_message():
    def handler(req):
        raise httpx.ConnectError("refused", request=req)

    c = LocalClient("http://localhost:8080/v1", "m", transport=transport(handler))
    with pytest.raises(LLMError, match="localhost:8080"):
        await c.list_models()


# ---------------------------------------------------------------- разбор текста


def test_parse_qwen_json_blocks_multiple():
    text = (
        '<tool_call>\n{"name": "add_items", "arguments": {"items": ["рис", "морковь"]}}\n</tool_call>\n'
        '<tool_call>\n{"name": "list_items", "arguments": {}}\n</tool_call>'
    )
    clean, calls = parse_text_tool_calls(text)
    assert [c.name for c in calls] == ["add_items", "list_items"]
    assert calls[0].arguments == {"items": ["рис", "морковь"]} and clean == ""


def test_parse_qwen3_coder_xml():
    text = "<tool_call>\n<function=add_items>\n<parameter=items>\n[\"лук\"]\n</parameter>\n</function>\n</tool_call>"
    _, calls = parse_text_tool_calls(text)
    assert calls[0].name == "add_items" and calls[0].arguments == {"items": ["лук"]}


def test_parse_string_arguments_and_unclosed_block():
    _, calls = parse_text_tool_calls('<tool_call>{"name": "add_items", "arguments": "{\\"items\\": [\\"ет\\"]}"}')
    assert calls[0].arguments == {"items": ["ет"]}


def test_parse_broken_block_is_not_lost():
    _, calls = parse_text_tool_calls("<tool_call>{name: add_items</tool_call>")
    assert calls[0].name == "__unparsed__" and "__invalid_json__" in calls[0].arguments


def test_parse_plain_text_untouched():
    assert parse_text_tool_calls("просто ответ") == ("просто ответ", [])


@pytest.mark.parametrize(
    "raw,clean",
    [("<think>a</think>b", "b"), ("a</think>\nb", "b"), ("b<think>незакрыто", "b"), ("b", "b")],
)
def test_strip_thinking(raw, clean):
    assert strip_thinking(raw) == clean


def test_factories(tmp_path):
    from config import load_config
    from core.llm import make_cloud_client, make_local_client

    p = tmp_path / "c.yaml"
    p.write_text("llm:\n  local_model: mlx-community/Qwen3-8B-4bit\n")
    cfg = load_config(p, env_file=tmp_path / "none.env")
    local = make_local_client(cfg)
    assert isinstance(local, LocalClient) and local.model == "mlx-community/Qwen3-8B-4bit"
    assert local.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
    assert make_cloud_client(cfg) is None


# ---------------------------------------------------------------- classify


@pytest.mark.parametrize(
    "output,expected",
    [
        ("personal", "personal"),
        ("  `home`. ", "home"),
        ("Label: general_complex", "general_complex"),
        ("general_simple, not general_complex", "general_simple"),
        ("не знаю", None),
    ],
)
def test_pick_label(output, expected):
    assert pick_label(output, ["personal", "home", "general_simple", "general_complex"]) == expected


async def test_classify_via_chat_and_default():
    labels = ["personal", "home", "general_simple", "general_complex"]
    llm = ScriptedLLM([ScriptedLLM.text("home"), ScriptedLLM.text("???")])
    assert await llm.classify("включи свет", labels) == "home"
    assert await llm.classify("что-то", labels) == "personal"  # первая (самая безопасная) метка
    assert "включи свет" in llm.calls[0][0][0]["content"]


# ---------------------------------------------------------------- заглушка


async def test_scripted_llm_order_and_recording():
    llm = ScriptedLLM(
        [
            ScriptedLLM.tool("add_items", items=["рис"]),
            lambda msgs, tools: ScriptedLLM.text(f"видел {len(msgs)} сообщений"),
        ]
    )
    r1 = await llm.chat([{"role": "user", "content": "a"}], TOOLS)
    assert r1.tool_calls[0].arguments == {"items": ["рис"]}
    r2 = await llm.chat([{"role": "user", "content": "a"}, r1.as_message()], TOOLS)
    assert r2.text == "видел 2 сообщений"
    assert llm.calls[0][1] == TOOLS
    with pytest.raises(AssertionError, match="исчерпан"):
        await llm.chat([])


async def test_scripted_llm_labels():
    llm = ScriptedLLM(labels=lambda t: "home" if "свет" in t else "bogus")
    assert await llm.classify("выключи свет", ["personal", "home"]) == "home"
    assert await llm.classify("x", ["personal", "home"]) == "personal"
