"""Загрузка, валидация и инициализация конфигурации `.ai-tasks/config.json`."""

from __future__ import annotations

import copy
import json
from pathlib import Path

AI_DIR_NAME = ".ai-tasks"
CONFIG_FILE_NAME = "config.json"

ROLES = ("planner", "executor", "reviewer")
PROVIDERS = ("openai_compatible", "anthropic", "claude_code")
ROLE_REQUIRED_KEYS = ("provider", "base_url", "model", "max_tokens")

# Примечание: у актуальных моделей Claude параметры сэмплирования (temperature)
# отклоняются API с ошибкой 400, поэтому для ролей Anthropic по умолчанию
# стоит null — поле в запрос не попадает. Для локальных моделей temperature задана.
DEFAULT_CONFIG: dict = {
    "roles": {
        "planner": {
            "provider": "anthropic",
            "base_url": "https://api.anthropic.com/v1/messages",
            "api_key_env": "ANTHROPIC_API_KEY",
            "model": "claude-opus-5-5",
            "temperature": None,
            "max_tokens": 16000,
            "input_price_per_1m": 4.0,
            "output_price_per_1m": 20.0,
        },
        "executor": {
            "provider": "openai_compatible",
            "base_url": "http://localhost:11434/v1/chat/completions",
            "api_key_env": "",
            "model": "qwen2.5-coder:14b",
            "temperature": 0.1,
            "max_tokens": 16000,  # запас под рассуждения reasoning-моделей (<think>)
            "input_price_per_1m": 0.0,
            "output_price_per_1m": 0.0,
        },
        "reviewer": {
            "provider": "anthropic",
            "base_url": "https://api.anthropic.com/v1/messages",
            "api_key_env": "ANTHROPIC_API_KEY",
            "model": "claude-opus-5-5",
            "temperature": None,
            "max_tokens": 16000,
            "input_price_per_1m": 4.0,
            "output_price_per_1m": 20.0,
        },
    },
    "context": {
        "max_total_chars": 24000,
        "max_file_chars": 8000,
        "ignore_patterns": [
            ".git",
            ".env",
            ".env.*",
            "*.pem",
            "*.key",
            "__pycache__",
            "node_modules",
            ".venv",
            "venv",
        ],
    },
    "checks": ["pytest"],
    "timeouts": {"llm_seconds": 1800, "check_seconds": 120},  # локальные модели бывают медленными
}


# Готовые настройки провайдеров для интерфейса. Названия моделей — примеры: их можно менять.
# Цены сторонних провайдеров меняются часто — для них стоит 0, впишите актуальные со страницы цен.
_OAI = "openai_compatible"
PROVIDER_PRESETS = [
    {"id": "ollama", "label": "Ollama (локально, бесплатно)", "provider": _OAI,
     "base_url": "http://localhost:11434/v1/chat/completions", "api_key_env": "", "model": "qwen2.5-coder:14b",
     "temperature": 0.1, "input_price_per_1m": 0.0, "output_price_per_1m": 0.0},
    {"id": "mlx", "label": "MLX / mlx_lm.server (локально, бесплатно)", "provider": _OAI,
     "base_url": "http://localhost:8080/v1/chat/completions", "api_key_env": "",
     "model": "впишите-тот-же-id-что-в---model", "temperature": 0.1,
     "input_price_per_1m": 0.0, "output_price_per_1m": 0.0},
    {"id": "lmstudio", "label": "LM Studio (локально, бесплатно)", "provider": _OAI,
     "base_url": "http://localhost:1234/v1/chat/completions", "api_key_env": "", "model": "qwen2.5-coder-14b-instruct",
     "temperature": 0.1, "input_price_per_1m": 0.0, "output_price_per_1m": 0.0},
    {"id": "deepseek", "label": "DeepSeek API", "provider": _OAI,
     "base_url": "https://api.deepseek.com/v1/chat/completions", "api_key_env": "DEEPSEEK_API_KEY",
     "model": "deepseek-chat", "temperature": 0.1, "input_price_per_1m": 0.0, "output_price_per_1m": 0.0},
    {"id": "openrouter", "label": "OpenRouter (сотни моделей)", "provider": _OAI,
     "base_url": "https://openrouter.ai/api/v1/chat/completions", "api_key_env": "OPENROUTER_API_KEY",
     "model": "qwen/qwen-2.5-coder-32b-instruct", "temperature": 0.1, "input_price_per_1m": 0.0, "output_price_per_1m": 0.0},
    {"id": "groq", "label": "Groq", "provider": _OAI,
     "base_url": "https://api.groq.com/openai/v1/chat/completions", "api_key_env": "GROQ_API_KEY",
     "model": "llama-3.3-70b-versatile", "temperature": 0.1, "input_price_per_1m": 0.0, "output_price_per_1m": 0.0},
    {"id": "openai", "label": "OpenAI", "provider": _OAI,
     "base_url": "https://api.openai.com/v1/chat/completions", "api_key_env": "OPENAI_API_KEY",
     "model": "gpt-4o-mini", "temperature": 0.1, "input_price_per_1m": 0.0, "output_price_per_1m": 0.0},
    {"id": "claude-code-opus", "label": "Claude Opus по подписке (через Claude Code)", "provider": "claude_code",
     "base_url": "claude", "api_key_env": "", "model": "opus", "temperature": None,
     "input_price_per_1m": 0.0, "output_price_per_1m": 0.0},
    {"id": "claude-code-sonnet", "label": "Claude Sonnet по подписке (через Claude Code)", "provider": "claude_code",
     "base_url": "claude", "api_key_env": "", "model": "sonnet", "temperature": None,
     "input_price_per_1m": 0.0, "output_price_per_1m": 0.0},
    {"id": "claude-haiku", "label": "Claude Haiku 5.5 (дешёвый Claude)", "provider": "anthropic",
     "base_url": "https://api.anthropic.com/v1/messages", "api_key_env": "ANTHROPIC_API_KEY",
     "model": "claude-haiku-5-5", "temperature": None, "input_price_per_1m": 0.10, "output_price_per_1m": 0.50},
    {"id": "claude-sonnet", "label": "Claude Sonnet 5.5", "provider": "anthropic",
     "base_url": "https://api.anthropic.com/v1/messages", "api_key_env": "ANTHROPIC_API_KEY",
     "model": "claude-sonnet-5-5", "temperature": None, "input_price_per_1m": 2.0, "output_price_per_1m": 10.0},
    {"id": "claude-opus", "label": "Claude Opus 5.5 (сильный)", "provider": "anthropic",
     "base_url": "https://api.anthropic.com/v1/messages", "api_key_env": "ANTHROPIC_API_KEY",
     "model": "claude-opus-5-5", "temperature": None, "input_price_per_1m": 4.0, "output_price_per_1m": 20.0},
]


class ConfigError(Exception):
    """Ошибка конфигурации (отсутствует, повреждена или невалидна)."""


def ai_dir(root: Path) -> Path:
    return Path(root) / AI_DIR_NAME


def config_path(root: Path) -> Path:
    return ai_dir(root) / CONFIG_FILE_NAME


def default_config() -> dict:
    return copy.deepcopy(DEFAULT_CONFIG)


def init_config(root: Path, force: bool = False) -> Path:
    """Создает `.ai-tasks/config.json`. Без force не перезаписывает существующий файл."""
    path = config_path(root)
    if path.exists() and not force:
        raise ConfigError(
            f"Файл {path} уже существует. Используйте --force для перезаписи."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(path)
    return path


def _merge_defaults(cfg: dict) -> dict:
    """Дополняет отсутствующие необязательные секции значениями по умолчанию."""
    merged = default_config()
    merged["roles"] = cfg.get("roles", {})
    ctx = dict(merged["context"])
    ctx.update(cfg.get("context") or {})
    merged["context"] = ctx
    timeouts = dict(merged["timeouts"])
    timeouts.update(cfg.get("timeouts") or {})
    merged["timeouts"] = timeouts
    if "checks" in cfg:
        merged["checks"] = cfg["checks"]
    return merged


def validate_config(cfg: dict) -> None:
    if not isinstance(cfg, dict):
        raise ConfigError("Конфигурация должна быть JSON-объектом.")
    roles = cfg.get("roles")
    if not isinstance(roles, dict):
        raise ConfigError("В конфигурации отсутствует секция 'roles'.")
    for role in ROLES:
        rc = roles.get(role)
        if not isinstance(rc, dict):
            raise ConfigError(f"Не настроена роль '{role}' в секции 'roles'.")
        for key in ROLE_REQUIRED_KEYS:
            if key not in rc or rc[key] in (None, ""):
                raise ConfigError(f"Роль '{role}': отсутствует обязательное поле '{key}'.")
        if rc["provider"] not in PROVIDERS:
            raise ConfigError(
                f"Роль '{role}': неизвестный provider '{rc['provider']}'. "
                f"Допустимо: {', '.join(PROVIDERS)}."
            )
        if not isinstance(rc["max_tokens"], int) or rc["max_tokens"] <= 0:
            raise ConfigError(f"Роль '{role}': max_tokens должен быть положительным целым.")
        temp = rc.get("temperature")
        if temp is not None and not isinstance(temp, (int, float)):
            raise ConfigError(f"Роль '{role}': temperature должна быть числом или null.")
        for price in ("input_price_per_1m", "output_price_per_1m"):
            if not isinstance(rc.get(price, 0), (int, float)):
                raise ConfigError(f"Роль '{role}': {price} должен быть числом.")
    ctx = cfg["context"]
    for key in ("max_total_chars", "max_file_chars"):
        if not isinstance(ctx.get(key), int) or ctx[key] <= 0:
            raise ConfigError(f"context.{key} должен быть положительным целым.")
    if not isinstance(ctx.get("ignore_patterns"), list) or not all(
        isinstance(p, str) for p in ctx["ignore_patterns"]
    ):
        raise ConfigError("context.ignore_patterns должен быть списком строк.")
    if not isinstance(cfg["checks"], list) or not all(isinstance(c, str) for c in cfg["checks"]):
        raise ConfigError("'checks' должен быть списком строк-команд.")
    for key in ("llm_seconds", "check_seconds"):
        val = cfg["timeouts"].get(key)
        if not isinstance(val, (int, float)) or val <= 0:
            raise ConfigError(f"timeouts.{key} должен быть положительным числом.")


def load_config(root: Path) -> dict:
    path = config_path(root)
    if not path.exists():
        raise ConfigError(
            f"Не найден {path}. Сначала выполните: python orchestrator.py init"
        )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Некорректный JSON в {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: ожидается JSON-объект.")
    cfg = _merge_defaults(raw)
    validate_config(cfg)
    return cfg
