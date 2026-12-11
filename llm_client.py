"""Унифицированный HTTP-клиент (только urllib) для OpenAI-совместимого API и Anthropic Messages API."""

from __future__ import annotations

import json
import os
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

ANTHROPIC_VERSION = "2023-06-01"
RETRY_STATUS = {429, 500, 502, 503, 504}
RETRY_DELAYS = (2, 5)  # пауза перед 2-й и 3-й попыткой
MAX_ATTEMPTS = 3
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


class LLMError(Exception):
    """Ошибка обращения к LLM: конфигурация, сеть, HTTP или формат ответа."""


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    stop_reason: str | None = None
    raw: dict = field(default_factory=dict)


# ------------------------------------------------------------------ parsing


def strip_thinking(text: str) -> str:
    """Убирает рассуждения reasoning-моделей (Qwen 3.x, DeepSeek-R1 и т.п.): <think>...</think>.

    Шаблон чата иногда сам открывает <think>, и тогда в ответе есть только закрывающий тег.
    Если рассуждение не закрыто (ответ обрезан по max_tokens), полезного текста нет.
    """
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].lstrip()
    if "<think>" in text:
        return text.split("<think>", 1)[0].rstrip()
    return text


def parse_openai_response(data: dict) -> LLMResponse:
    try:
        choice = data["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"Неожиданный формат ответа openai_compatible: нет choices[0].message.content ({exc})") from exc
    if isinstance(content, list):  # некоторые серверы отдают content частями
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    usage = data.get("usage") or {}
    return LLMResponse(
        text=strip_thinking(content or ""),
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        stop_reason=choice.get("finish_reason"),
        raw=data,
    )


def parse_anthropic_response(data: dict) -> LLMResponse:
    if data.get("type") == "error":
        err = data.get("error") or {}
        raise LLMError(f"Anthropic API error: {err.get('type')}: {err.get('message')}")
    content = data.get("content")
    if not isinstance(content, list):
        raise LLMError("Неожиданный формат ответа anthropic: поле content отсутствует или не список.")
    stop_reason = data.get("stop_reason")
    if stop_reason == "refusal":
        details = data.get("stop_details") or {}
        raise LLMError(f"Модель отклонила запрос (stop_reason=refusal, category={details.get('category')}).")
    # content[0] у моделей с thinking может быть блоком размышлений — берем текстовые блоки.
    texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
    if not texts:
        raise LLMError("Ответ anthropic не содержит текстовых блоков (content[].text).")
    usage = data.get("usage") or {}
    return LLMResponse(
        text="".join(texts),
        prompt_tokens=int(usage.get("input_tokens") or 0),
        completion_tokens=int(usage.get("output_tokens") or 0),
        stop_reason=stop_reason,
        raw=data,
    )


# ------------------------------------------------------------------ client


def _is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, (socket.timeout, TimeoutError)):
        return True
    return False


class LLMClient:
    def __init__(self, role: str, role_cfg: dict, timeout: float = 300, sleep=time.sleep):
        self.role = role
        self.cfg = role_cfg
        self.timeout = timeout
        self.sleep = sleep

    # --- request building
    def _api_key(self) -> str | None:
        env_name = (self.cfg.get("api_key_env") or "").strip()
        if not env_name:
            return None
        key = os.environ.get(env_name, "").strip()
        if not key:
            try:
                import registry  # ключи, сохраненные через интерфейс (~/.task-orchestrator/secrets.json)
                key = registry.get_secret(env_name)
            except Exception:  # noqa: BLE001
                key = ""
        if not key:
            raise LLMError(
                f"Роль '{self.role}': не найден ключ {env_name}. Задайте его в интерфейсе "
                f"(«Модели» → ключ) или переменной окружения: export {env_name}=..."
            )
        return key

    def build_request(self, system: str, user: str) -> tuple[str, dict, dict]:
        provider = self.cfg["provider"]
        key = self._api_key()
        temperature = self.cfg.get("temperature")
        if provider == "openai_compatible":
            headers = {"Content-Type": "application/json"}
            if key:
                headers["Authorization"] = f"Bearer {key}"
            body = {
                "model": self.cfg["model"],
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "max_tokens": self.cfg["max_tokens"],
            }
        elif provider == "anthropic":
            if not key:
                raise LLMError(f"Роль '{self.role}': для provider=anthropic требуется api_key_env.")
            headers = {
                "x-api-key": key,
                "anthropic-version": ANTHROPIC_VERSION,
                "content-type": "application/json",
            }
            body = {
                "model": self.cfg["model"],
                "system": system,
                "messages": [{"role": "user", "content": user}],
                "max_tokens": self.cfg["max_tokens"],
            }
        else:
            raise LLMError(f"Неизвестный provider: {provider}")
        if temperature is not None:
            body["temperature"] = temperature
        return self.cfg["base_url"], headers, body

    def _opener(self, url: str):
        host = (urllib.parse.urlsplit(url).hostname or "").lower()
        if host in LOCAL_HOSTS:
            # Локальный Ollama / LM Studio / vLLM не должен уходить через HTTP(S)_PROXY.
            return urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return urllib.request.build_opener()

    # --- call
    def complete(self, system: str, user: str) -> LLMResponse:
        data = self._post(*self.build_request(system, user))
        if self.cfg["provider"] == "anthropic":
            result = parse_anthropic_response(data)
        else:
            result = parse_openai_response(data)
        if result.stop_reason in ("max_tokens", "length"):
            print(
                f"[{self.role}] предупреждение: ответ обрезан по max_tokens={self.cfg['max_tokens']}",
                file=sys.stderr,
            )
        return result

    def ping(self) -> str:
        """Короткий реальный запрос для проверки подключения (без повторов). Возвращает описание."""
        cfg = dict(self.cfg, max_tokens=min(int(self.cfg.get("max_tokens", 64)), 64))
        probe = LLMClient(self.role, cfg, timeout=min(self.timeout, 30), sleep=self.sleep)
        probe.max_attempts = 1
        data = probe._post(*probe.build_request("Отвечай одним словом.", "Ответь: ок"))
        usage = data.get("usage") or {}
        tokens = (usage.get("prompt_tokens") or usage.get("input_tokens") or 0) + (
            usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        return f"отвечает ({data.get('model') or cfg['model']}, {tokens} ток.)"

    max_attempts = MAX_ATTEMPTS

    def _post(self, url: str, headers: dict, body: dict) -> dict:
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        opener = self._opener(url)
        last_error = ""
        attempts = self.max_attempts
        for attempt in range(1, attempts + 1):
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            try:
                with opener.open(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                break
            except urllib.error.HTTPError as exc:
                detail = _read_error_body(exc)
                last_error = f"HTTP {exc.code}: {detail}"
                if exc.code not in RETRY_STATUS:
                    raise LLMError(f"[{self.role}] {url} -> {last_error}") from exc
            except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as exc:
                if not _is_timeout(exc):
                    reason = getattr(exc, "reason", exc)
                    raise LLMError(f"[{self.role}] не удалось подключиться к {url}: {reason}") from exc
                last_error = f"таймаут {self.timeout}с"
            if attempt < attempts:
                delay = RETRY_DELAYS[attempt - 1]
                print(
                    f"[{self.role}] попытка {attempt}/{attempts} не удалась ({last_error}); повтор через {delay}с",
                    file=sys.stderr,
                )
                self.sleep(delay)
        else:
            raise LLMError(f"[{self.role}] {url}: исчерпаны попытки ({attempts}), последняя ошибка: {last_error}")

        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LLMError(f"[{self.role}] некорректный JSON в ответе {url}: {exc}") from exc
        if not isinstance(data, dict):
            raise LLMError(f"[{self.role}] ответ {url} не является JSON-объектом.")
        return data


def _read_error_body(exc: urllib.error.HTTPError) -> str:
    try:
        text = exc.read().decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return exc.reason or ""
    return text[:500] or (exc.reason or "")
