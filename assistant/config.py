"""Загрузка конфигурации: config.yaml + переменные окружения (.env).

Порядок приоритета (от низшего к высшему):
  1. значения по умолчанию из DEFAULTS;
  2. config.yaml (путь можно задать переменной ASSISTANT_CONFIG);
  3. секреты из окружения / .env: TELEGRAM_TOKEN, CLOUD_API_KEY, HA_TOKEN.

Секреты в config.yaml не хранятся: только в .env.
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

ROUTER_MODES = ("force_cloud", "force_local", "hybrid")
ALL_SERVICES = ("calendar", "reminders", "shopping", "expenses", "home")
# Сервисы с рабочим MCP-сервером (контрольная точка 1). Остальные пока заглушки с TODO.
IMPLEMENTED_SERVICES = ("reminders", "shopping", "home")

DEFAULTS: dict[str, Any] = {
    "user": {
        "timezone": "Asia/Almaty",
        "language": "ru",
        "allowed_telegram_ids": [],
        "profile": {"name": "", "city": "", "contacts": []},
    },
    "llm": {
        # Локальная модель: mlx_lm.server (OpenAI-совместимый API) на этом компьютере.
        "base_url": "http://localhost:8080/v1",
        "local_model": "mlx-community/Qwen2.5-7B-Instruct-4bit",
        "classifier_model": None,  # None -> та же, что local_model
        "temperature": 0.0,
        "timeout_s": 180.0,
        # Передаётся шаблону чата; для Qwen3 отключает «размышления» (быстрее, меньше токенов).
        "chat_template_kwargs": {"enable_thinking": False},
    },
    "embeddings": {
        "backend": "sentence_transformers",  # локально, без сервера
        "model": "BAAI/bge-m3",
        "device": "auto",  # auto -> mps на Маке, иначе cpu
    },
    "cloud": {
        "base_url": "",  # например https://api.openai.com/v1
        "model": "",
        "timeout_s": 60.0,
    },
    "router": {"mode": "hybrid"},
    "storage": {
        "data_dir": "data",
        "db_file": "assistant.db",
        "chroma_dir": "chroma",
        "encrypt": False,
    },
    "home_assistant": {
        "mode": "mock",  # mock | real
        "url": "http://homeassistant.local:8123",
        "mock_file": "services/mock_home.json",
    },
    "services": list(IMPLEMENTED_SERVICES),
    "web": {"host": "127.0.0.1", "port": 8000},
    "agent": {"max_steps": 8},
}


class ConfigError(ValueError):
    pass


@dataclass
class UserConfig:
    timezone: str
    language: str
    allowed_telegram_ids: list[int]
    profile: dict[str, Any]


@dataclass
class LLMConfig:
    base_url: str
    local_model: str
    classifier_model: str | None
    temperature: float
    timeout_s: float
    chat_template_kwargs: dict[str, Any]

    @property
    def classifier(self) -> str:
        return self.classifier_model or self.local_model


@dataclass
class EmbeddingsConfig:
    backend: str
    model: str
    device: str


@dataclass
class CloudConfig:
    base_url: str
    model: str
    timeout_s: float
    api_key: str = field(default="", repr=False)

    @property
    def enabled(self) -> bool:
        """Облако считается настроенным, только если заданы адрес, модель и ключ."""
        return bool(self.base_url and self.model and self.api_key)


@dataclass
class StorageConfig:
    data_dir: Path
    db_file: str
    chroma_dir: str
    encrypt: bool

    @property
    def db_path(self) -> Path:
        return self.data_dir / self.db_file

    @property
    def chroma_path(self) -> Path:
        return self.data_dir / self.chroma_dir


@dataclass
class HomeAssistantConfig:
    mode: str
    url: str
    mock_file: Path
    token: str = field(default="", repr=False)


@dataclass
class WebConfig:
    host: str
    port: int


@dataclass
class Config:
    user: UserConfig
    llm: LLMConfig
    embeddings: EmbeddingsConfig
    cloud: CloudConfig
    router_mode: str
    storage: StorageConfig
    home_assistant: HomeAssistantConfig
    services: list[str]
    web: WebConfig
    max_steps: int
    telegram_token: str = field(default="", repr=False)
    source: Path | None = None


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _resolve(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else BASE_DIR / p


def load_config(path: str | Path | None = None, env_file: str | Path | None = None) -> Config:
    """Загружает конфигурацию. Без config.yaml работает на значениях по умолчанию."""
    env_path = Path(env_file) if env_file else BASE_DIR / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)

    if path is None:
        path = os.environ.get("ASSISTANT_CONFIG") or BASE_DIR / "config.yaml"
    path = Path(path)
    raw: dict[str, Any] = {}
    source = None
    if path.exists():
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        source = path
    data = _deep_merge(DEFAULTS, raw)

    mode = data["router"]["mode"]
    if mode not in ROUTER_MODES:
        raise ConfigError(f"router.mode должен быть одним из {ROUTER_MODES}, получено: {mode!r}")
    unknown = [s for s in data["services"] if s not in ALL_SERVICES]
    if unknown:
        raise ConfigError(f"Неизвестные сервисы в конфиге: {unknown}; доступны: {ALL_SERVICES}")
    llm = data["llm"]
    if not llm["local_model"]:
        raise ConfigError("llm.local_model не задан: укажите имя модели Qwen, загруженной в mlx_lm.server")
    if data["embeddings"]["backend"] != "sentence_transformers":
        raise ConfigError("embeddings.backend: пока поддерживается только sentence_transformers")
    if data["home_assistant"]["mode"] not in ("mock", "real"):
        raise ConfigError("home_assistant.mode должен быть 'mock' или 'real'")

    u = data["user"]
    return Config(
        user=UserConfig(
            timezone=u["timezone"],
            language=u["language"],
            allowed_telegram_ids=[int(x) for x in u["allowed_telegram_ids"] or []],
            profile=u["profile"] or {},
        ),
        llm=LLMConfig(**{**llm, "base_url": llm["base_url"].rstrip("/"),
                         "chat_template_kwargs": llm["chat_template_kwargs"] or {}}),
        embeddings=EmbeddingsConfig(**data["embeddings"]),
        cloud=CloudConfig(**data["cloud"], api_key=os.environ.get("CLOUD_API_KEY", "")),
        router_mode=mode,
        storage=StorageConfig(
            data_dir=_resolve(data["storage"]["data_dir"]),
            db_file=data["storage"]["db_file"],
            chroma_dir=data["storage"]["chroma_dir"],
            encrypt=bool(data["storage"]["encrypt"]),
        ),
        home_assistant=HomeAssistantConfig(
            mode=data["home_assistant"]["mode"],
            url=data["home_assistant"]["url"].rstrip("/"),
            mock_file=_resolve(data["home_assistant"]["mock_file"]),
            token=os.environ.get("HA_TOKEN", ""),
        ),
        services=list(data["services"]),
        web=WebConfig(host=data["web"]["host"], port=int(data["web"]["port"])),
        max_steps=int(data["agent"]["max_steps"]),
        telegram_token=os.environ.get("TELEGRAM_TOKEN", ""),
        source=source,
    )
