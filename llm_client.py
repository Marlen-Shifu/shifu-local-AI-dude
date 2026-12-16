"""Унифицированный HTTP-клиент (только urllib) для OpenAI-совместимого API и Anthropic Messages API."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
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


# ------------------------------------------------------------------ Claude Code (подписка)

# Где обычно лежит claude, если программу запустили не из терминала (PATH урезан).
CLAUDE_FALLBACK_PATHS = (
    "~/.local/bin/claude", "~/.claude/local/claude", "/opt/homebrew/bin/claude", "/usr/local/bin/claude",
)


def find_claude_binary(configured: str = "claude") -> str | None:
    """Путь к CLI Claude Code: из base_url роли (путь или имя), TASK_ORCH_CLAUDE_BIN, PATH, типичные места."""
    override = os.environ.get("TASK_ORCH_CLAUDE_BIN")
    if override:
        return override
    configured = (configured or "claude").strip()
    if os.sep in configured or configured.startswith("~"):
        path = os.path.expanduser(configured)
        return path if os.access(path, os.X_OK) else None
    found = shutil.which(configured)
    if found:
        return found
    for cand in CLAUDE_FALLBACK_PATHS:
        path = os.path.expanduser(cand)
        if os.access(path, os.X_OK):
            return path
    return None


def claude_code_env() -> dict:
    """Окружение для claude -p: без ANTHROPIC_API_KEY, иначе Claude Code возьмет платный API вместо подписки."""
    return {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}


def parse_claude_code_output(stdout: str) -> LLMResponse:
    text = (stdout or "").strip()
    data = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        for line in reversed(text.splitlines()):  # на случай лишнего вывода перед JSON
            try:
                data = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
    if isinstance(data, list):  # некоторые версии отдают массив событий
        data = next((e for e in reversed(data) if isinstance(e, dict) and e.get("type") == "result"), None)
    if not isinstance(data, dict):
        raise LLMError(f"Claude Code вернул не JSON: {text[:300]}")
    if data.get("is_error") or data.get("subtype") not in (None, "success"):
        raise LLMError(f"Claude Code: ошибка: {str(data.get('result') or data.get('subtype'))[:500]}")
    usage = data.get("usage") or {}
    prompt = sum(int(usage.get(k) or 0) for k in
                 ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    return LLMResponse(
        text=str(data.get("result") or ""),
        prompt_tokens=prompt,
        completion_tokens=int(usage.get("output_tokens") or 0),
        stop_reason=data.get("stop_reason"),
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

    # --- Claude Code CLI
    def _claude_code(self, system: str, user: str, timeout: float) -> LLMResponse:
        binary = find_claude_binary(self.cfg.get("base_url") or "claude")
        if not binary:
            raise LLMError(
                f"[{self.role}] не найден Claude Code (команда claude). Установите его и войдите "
                "в подписку командой `claude`, или укажите полный путь к claude в поле «Адрес API»."
            )
        cmd = [
            binary, "-p",
            "--model", self.cfg["model"],
            "--output-format", "json",
            "--tools", "",                     # только текст: без чтения файлов и команд
            "--system-prompt", system,         # заменяет системный промпт Claude Code
            "--no-session-persistence",
            "--strict-mcp-config",
            "--disable-slash-commands",
        ]
        # Пустая временная папка: чтобы не подхватывался CLAUDE.md и настройки чужого проекта.
        with tempfile.TemporaryDirectory(prefix="orch-claude-") as cwd:
            try:
                proc = subprocess.run(
                    cmd, input=user, capture_output=True, text=True, encoding="utf-8",
                    timeout=timeout, cwd=cwd, env=claude_code_env(),
                )
            except subprocess.TimeoutExpired as exc:
                raise LLMError(f"[{self.role}] Claude Code не ответил за {timeout:.0f}с") from exc
            except OSError as exc:
                raise LLMError(f"[{self.role}] не удалось запустить {binary}: {exc}") from exc
        if proc.returncode != 0 and not proc.stdout.strip():
            err = (proc.stderr or "").strip()[-500:]
            hint = ""
            if "log" in err.lower() and ("in" in err.lower() or "auth" in err.lower()):
                hint = " Похоже, нужен вход: запустите в терминале `claude` и выполните /login."
            raise LLMError(f"[{self.role}] Claude Code завершился с кодом {proc.returncode}: {err}{hint}")
        try:
            return parse_claude_code_output(proc.stdout)
        except LLMError as exc:
            raise LLMError(f"[{self.role}] {exc}") from exc

    # --- call
    def complete(self, system: str, user: str) -> LLMResponse:
        if self.cfg["provider"] == "claude_code":
            return self._claude_code(system, user, self.timeout)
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
        if self.cfg["provider"] == "claude_code":
            res = self._claude_code("Отвечай одним словом.", "Ответь: ок", min(self.timeout, 90))
            model = next(iter((res.raw.get("modelUsage") or {}).keys()), self.cfg["model"])
            return f"отвечает по подписке ({model}, {res.prompt_tokens + res.completion_tokens} ток.)"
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
