"""LLM-клиенты: общий интерфейс, LocalClient (MLX), CloudClient и ScriptedLLM (заглушка для тестов).

LocalClient и CloudClient говорят по одному OpenAI-совместимому протоколу (/v1/chat/completions)
и различаются только адресом, моделью и ключом. Где работает модель, определяет класс клиента,
а не протокол: маршрутизатор и журнал отличают локальный вызов от облачного по классу.

Внутренний формат сообщений:
    {"role": "system" | "user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": [ToolCall, ...]}
    {"role": "tool", "content": str, "tool_call_id": str, "name": str}

Описания инструментов в формате OpenAI:
    {"type": "function", "function": {"name": ..., "description": ..., "parameters": {JSON Schema}}}

Вызовы инструментов от mlx_lm.server. В mlx-lm 0.32.2 (проверено по исходникам) сервер сам выбирает
разборщик по шаблону чата модели: для Qwen2.5/Qwen3 это json_tools (`<tool_call>{json}</tool_call>`),
для Qwen3-Coder — qwen3_coder (`<tool_call><function=...>`), и возвращает структурированные `tool_calls`.
Более старые версии сервера или модели без разборщика оставляют вызов текстом в `content`; на этот
случай есть parse_text_tool_calls(). Если сервер не смог разобрать испорченный JSON, он молча
отбрасывает вызов: тогда в ответе нет ни tool_calls, ни текста вызова.
"""
from __future__ import annotations

import abc
import json
import logging
import re
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

log = logging.getLogger(__name__)

Message = dict[str, Any]
ToolSpec = dict[str, Any]


# ---------------------------------------------------------------- данные


def new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:12]}"


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str = field(default_factory=new_call_id)


@dataclass
class Reply:
    text: str
    tool_calls: list[ToolCall]
    model: str
    latency_ms: float
    # Откуда взяты вызовы: "structured" (поле tool_calls), "text" (разобраны из текста) или "" (вызовов нет)
    tool_calls_source: str = ""
    raw: dict[str, Any] | None = field(default=None, repr=False)

    def as_message(self) -> Message:
        """Ответ модели в виде сообщения для истории диалога."""
        return {"role": "assistant", "content": self.text, "tool_calls": list(self.tool_calls)}


# ---------------------------------------------------------------- ошибки


class LLMError(RuntimeError):
    """Ошибка обращения к модели (сеть, HTTP, некорректный ответ)."""


class ToolsNotSupportedError(LLMError):
    """Модель или сервер не поддерживает вызов инструментов."""

    def __init__(self, model: str, detail: str = ""):
        self.model = model
        super().__init__(
            f"Модель «{model}» не поддерживает вызов инструментов (tools). "
            f"Выберите модель с поддержкой tools (например, Qwen2.5-Instruct или Qwen3). {detail}".strip()
        )


# ---------------------------------------------------------------- разбор текста модели


def strip_thinking(text: str) -> str:
    """Убирает рассуждения reasoning-моделей (Qwen3 и др.): <think>...</think>.
    Шаблон чата иногда сам открывает <think>, тогда в ответе есть только закрывающий тег.
    (Подход взят из llm_client.py оркестратора.)"""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].lstrip()
    if "<think>" in text:
        return text.split("<think>", 1)[0].rstrip()
    return text


_TOOL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
_XML_FUNC = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*(?:</function>|$)", re.S)
_XML_PARAM = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)


def _xml_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse_text_tool_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Достаёт вызовы инструментов из текста ответа Qwen.

    Поддерживаются два формата:
      <tool_call>{"name": "add_items", "arguments": {"items": ["рис"]}}</tool_call>       (Qwen2.5 / Qwen3)
      <tool_call><function=add_items><parameter=items>["рис"]</parameter></function></tool_call>  (Qwen3-Coder)

    Возвращает (текст без блоков вызовов, список вызовов). Блок с невалидным содержимым превращается
    в вызов с аргументом __invalid_json__: модуль безопасности его отклонит и это попадёт в журнал,
    а не потеряется молча.
    """
    calls: list[ToolCall] = []
    for block in _TOOL_BLOCK.findall(text):
        fm = _XML_FUNC.search(block)
        if fm:
            args = {k: _xml_value(v) for k, v in _XML_PARAM.findall(fm.group(2))}
            calls.append(ToolCall(name=fm.group(1), arguments=args))
            continue
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            calls.append(ToolCall(name="__unparsed__", arguments={"__invalid_json__": block}))
            continue
        if not isinstance(obj, dict) or "name" not in obj:
            calls.append(ToolCall(name="__unparsed__", arguments={"__invalid_json__": block}))
            continue
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            args = _parse_json_args(args)
        calls.append(ToolCall(name=str(obj["name"]), arguments=args if isinstance(args, dict) else {}))
    clean = _TOOL_BLOCK.sub("", text).strip() if calls else text
    return clean, calls


def _parse_json_args(s: str) -> dict[str, Any]:
    if not s.strip():
        return {}
    try:
        val = json.loads(s)
    except json.JSONDecodeError:
        # Невалидные аргументы не «чиним»: модуль безопасности отклонит вызов по схеме.
        return {"__invalid_json__": s}
    return val if isinstance(val, dict) else {"__invalid_json__": s}


# ---------------------------------------------------------------- интерфейс


CLASSIFY_PROMPT = (
    "Classify the user's request into exactly one of these labels: {labels}.\n"
    "{hints}"
    "Answer with the label only, without explanations.\n\n"
    "Request: {text}"
)


def pick_label(output: str, labels: Sequence[str]) -> str | None:
    """Ищет метку в ответе модели: точное совпадение, затем самое раннее вхождение."""
    cleaned = output.strip().strip("`\"'.").lower()
    lowered = {lbl.lower(): lbl for lbl in labels}
    if cleaned in lowered:
        return lowered[cleaned]
    found = []
    for lbl in labels:
        m = re.search(rf"(?<![\w]){re.escape(lbl.lower())}(?![\w])", output.lower())
        if m:
            found.append((m.start(), lbl))
    return min(found)[1] if found else None


class LLMClient(abc.ABC):
    """Общий интерфейс клиентов моделей."""

    model: str
    is_local: bool = True

    @abc.abstractmethod
    async def chat(self, messages: list[Message], tools: list[ToolSpec] | None = None) -> Reply: ...

    async def classify(
        self,
        text: str,
        labels: Sequence[str],
        hints: str = "",
        default: str | None = None,
    ) -> str:
        """Относит текст к одной из меток. Если модель ответила не по формату, возвращает default
        (по умолчанию первую метку; вызывающий код ставит первой самую безопасную)."""
        if not labels:
            raise ValueError("labels пуст")
        prompt = CLASSIFY_PROMPT.format(
            labels=", ".join(labels), hints=(hints.strip() + "\n") if hints else "", text=text
        )
        reply = await self.chat([{"role": "user", "content": prompt}], tools=None)
        label = pick_label(reply.text, labels)
        if label is None:
            log.warning("classify: модель %s ответила вне меток: %r", reply.model, reply.text[:200])
            return default if default is not None else labels[0]
        return label

    async def aclose(self) -> None:
        return None


# ---------------------------------------------------------------- OpenAI-совместимый клиент


def _error_text(resp: httpx.Response) -> str:
    try:
        data = resp.json()
    except ValueError:
        return resp.text[:500]
    err = data.get("error", data) if isinstance(data, dict) else data
    if isinstance(err, dict):
        err = err.get("message", err)
    return str(err)[:500]


def _looks_like_no_tools(status: int, err: str) -> bool:
    e = err.lower()
    return status in (400, 404, 422, 500) and "tool" in e and ("not support" in e or "unsupported" in e)


class OpenAICompatClient(LLMClient):
    """Клиент OpenAI-совместимого API: {base_url}/chat/completions и {base_url}/models."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout_s: float = 60.0,
        temperature: float = 0.0,
        extra_body: dict[str, Any] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.extra_body = extra_body or {}
        self._timeout = httpx.Timeout(timeout_s, connect=10.0)
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def _http(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url, timeout=self._timeout, headers=self._headers, transport=self._transport
            )
        return self._client

    async def _request(self, method: str, url: str, **kw) -> httpx.Response:
        """Запрос с одним повтором при сетевой ошибке (соединение, таймаут)."""
        last: Exception | None = None
        for attempt in (1, 2):
            try:
                return await self._http().request(method, url, **kw)
            except httpx.TransportError as e:
                last = e
                log.warning("%s %s%s: сетевая ошибка (попытка %d): %r", method, self.base_url, url, attempt, e)
        raise LLMError(f"Сервер модели недоступен ({self.base_url}): {last!r}") from last

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @staticmethod
    def to_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
        out = []
        for m in messages:
            role = m["role"]
            if role == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)},
                        }
                        for tc in m["tool_calls"]
                    ]
                out.append(msg)
            elif role == "tool":
                out.append(
                    {"role": "tool", "tool_call_id": m["tool_call_id"], "name": m.get("name", ""), "content": m["content"]}
                )
            else:
                out.append({"role": role, "content": m["content"]})
        return out

    async def chat(self, messages: list[Message], tools: list[ToolSpec] | None = None) -> Reply:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self.to_openai_messages(messages),
            "temperature": self.temperature,
            "stream": False,
            **self.extra_body,
        }
        if tools:
            payload["tools"] = tools
        t0 = time.perf_counter()
        resp = await self._request("POST", "/chat/completions", json=payload)
        latency = (time.perf_counter() - t0) * 1000
        if resp.status_code != 200:
            err = _error_text(resp)
            if tools and _looks_like_no_tools(resp.status_code, err):
                raise ToolsNotSupportedError(self.model, err)
            if resp.status_code == 404:
                raise LLMError(f"{self.base_url}: модель «{self.model}» не найдена или неверный адрес: {err}")
            raise LLMError(f"{self.base_url}/chat/completions вернул {resp.status_code}: {err}")
        data = resp.json()
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"Некорректный ответ {self.base_url}: {str(data)[:300]}") from e

        text = strip_thinking(msg.get("content") or "")
        calls = [
            ToolCall(
                name=tc["function"]["name"],
                arguments=_parse_json_args(tc["function"].get("arguments") or "")
                if isinstance(tc["function"].get("arguments"), str) or tc["function"].get("arguments") is None
                else tc["function"]["arguments"],
                id=tc.get("id") or new_call_id(),
            )
            for tc in msg.get("tool_calls") or []
        ]
        source = "structured" if calls else ""
        if not calls and tools and "<tool_call>" in text:
            text, calls = parse_text_tool_calls(text)
            source = "text" if calls else ""
        return Reply(
            text=text,
            tool_calls=calls,
            model=data.get("model") or self.model,
            latency_ms=latency,
            tool_calls_source=source,
            raw=data,
        )

    async def list_models(self) -> list[str]:
        resp = await self._request("GET", "/models")
        if resp.status_code != 200:
            raise LLMError(f"{self.base_url}/models вернул {resp.status_code}: {_error_text(resp)}")
        return [m["id"] for m in resp.json().get("data", [])]

    async def probe_tools(self) -> Reply:
        """Проверка на реальной модели: попросить заведомо инструментальное действие.
        Если вызова нет — модель или сервер, скорее всего, не поддерживает tools (mlx_lm.server в этом
        случае не возвращает ошибку, а только пишет предупреждение в свой лог)."""
        tool = {
            "type": "function",
            "function": {
                "name": "add_items",
                "description": "Add items to the shopping list",
                "parameters": {
                    "type": "object",
                    "properties": {"items": {"type": "array", "items": {"type": "string"}}},
                    "required": ["items"],
                },
            },
        }
        reply = await self.chat([{"role": "user", "content": "Добавь молоко в список покупок"}], [tool])
        if not reply.tool_calls:
            raise ToolsNotSupportedError(
                reply.model,
                f"Модель ответила текстом вместо вызова add_items: {reply.text[:200]!r}. "
                "Проверьте лог mlx_lm.server на «model does not support tool calling».",
            )
        return reply


class LocalClient(OpenAICompatClient):
    """Локальная модель: mlx_lm.server на этом компьютере (по умолчанию http://localhost:8080/v1)."""

    is_local = True


class CloudClient(OpenAICompatClient):
    """Облачная модель (любой OpenAI-совместимый API). Сюда никогда не уходят персональные данные:
    это обеспечивает маршрутизатор."""

    is_local = False

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float = 60.0, **kw):
        super().__init__(base_url, model, api_key=api_key, timeout_s=timeout_s, **kw)


# ---------------------------------------------------------------- заглушка для тестов


ScriptStep = Reply | Callable[[list[Message], list[ToolSpec] | None], Reply]


class ScriptedLLM(LLMClient):
    """Заглушка LLM: отдаёт заранее заданные ответы по порядку и запоминает, что ей прислали.

    Шаг сценария — готовый Reply или функция (messages, tools) -> Reply.
    Если сценарий закончился, бросает AssertionError: тест увидит лишний вызов модели.
    """

    def __init__(
        self,
        script: Sequence[ScriptStep] = (),
        model: str = "scripted",
        labels: dict[str, str] | Callable[[str], str] | None = None,
        is_local: bool = True,
    ):
        self.model = model
        self.is_local = is_local
        self.script = list(script)
        self.calls: list[tuple[list[Message], list[ToolSpec] | None]] = []
        self.classify_calls: list[str] = []
        self._labels = labels

    @staticmethod
    def text(text: str, model: str = "scripted") -> Reply:
        return Reply(text=text, tool_calls=[], model=model, latency_ms=0.0)

    @staticmethod
    def tool(name: str, model: str = "scripted", **arguments: Any) -> Reply:
        return Reply(
            text="",
            tool_calls=[ToolCall(name=name, arguments=arguments)],
            model=model,
            latency_ms=0.0,
            tool_calls_source="structured",
        )

    async def chat(self, messages: list[Message], tools: list[ToolSpec] | None = None) -> Reply:
        self.calls.append(([dict(m) for m in messages], tools))
        if not self.script:
            raise AssertionError(f"ScriptedLLM: сценарий исчерпан (вызов №{len(self.calls)})")
        step = self.script.pop(0)
        reply = step(messages, tools) if callable(step) else step
        if not reply.model:
            reply.model = self.model
        return reply

    async def classify(self, text: str, labels: Sequence[str], hints: str = "", default: str | None = None) -> str:
        self.classify_calls.append(text)
        if self._labels is None:
            return await super().classify(text, labels, hints, default)
        label = self._labels(text) if callable(self._labels) else self._labels.get(text)
        if label not in labels:
            return default if default is not None else labels[0]
        return label


# ---------------------------------------------------------------- фабрика


def make_local_client(cfg, model: str | None = None, timeout_s: float | None = None) -> LocalClient:
    return LocalClient(
        base_url=cfg.llm.base_url,
        model=model or cfg.llm.local_model,
        timeout_s=timeout_s or cfg.llm.timeout_s,
        temperature=cfg.llm.temperature,
        extra_body={"chat_template_kwargs": cfg.llm.chat_template_kwargs} if cfg.llm.chat_template_kwargs else None,
    )


def make_cloud_client(cfg) -> CloudClient | None:
    """None, если облако не настроено (нет base_url, модели или ключа)."""
    if not cfg.cloud.enabled:
        return None
    return CloudClient(
        base_url=cfg.cloud.base_url,
        api_key=cfg.cloud.api_key,
        model=cfg.cloud.model,
        timeout_s=cfg.cloud.timeout_s,
        temperature=cfg.llm.temperature,
    )
