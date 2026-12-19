import pytest

from config import BASE_DIR, ConfigError, load_config


def _write(tmp_path, text):
    p = tmp_path / "config.yaml"
    p.write_text(text, encoding="utf-8")
    return p


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    # setenv запоминает исходное состояние, поэтому значения из .env, загруженные в тесте, не утекут
    for k in ("TELEGRAM_TOKEN", "CLOUD_API_KEY", "HA_TOKEN", "ASSISTANT_CONFIG"):
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)


def test_defaults_without_file(tmp_path):
    cfg = load_config(tmp_path / "missing.yaml", env_file=tmp_path / "none.env")
    assert cfg.source is None
    assert cfg.user.timezone == "Asia/Almaty"
    assert cfg.router_mode == "hybrid"
    assert cfg.llm.base_url == "http://localhost:8080/v1"
    assert "Qwen" in cfg.llm.local_model and cfg.llm.classifier == cfg.llm.local_model
    assert cfg.llm.chat_template_kwargs == {"enable_thinking": False}
    assert cfg.embeddings.model == "BAAI/bge-m3"
    assert cfg.max_steps == 8
    assert cfg.web.host == "127.0.0.1"
    assert set(cfg.services) == {"reminders", "shopping", "home"}
    assert not cfg.cloud.enabled


def test_yaml_overrides_and_model_is_config(tmp_path):
    p = _write(
        tmp_path,
        "llm:\n  local_model: mlx-community/Qwen3-8B-4bit\nrouter:\n  mode: force_local\nservices: [shopping]\n"
        "user:\n  allowed_telegram_ids: ['123']\n",
    )
    cfg = load_config(p, env_file=tmp_path / "none.env")
    assert cfg.llm.local_model == "mlx-community/Qwen3-8B-4bit"
    assert cfg.llm.base_url == "http://localhost:8080/v1"  # остальное по умолчанию
    assert cfg.router_mode == "force_local"
    assert cfg.services == ["shopping"]
    assert cfg.user.allowed_telegram_ids == [123]


def test_secrets_from_env_file(tmp_path):
    env = tmp_path / ".env"
    env.write_text("CLOUD_API_KEY=sk-test\nTELEGRAM_TOKEN=tg\nHA_TOKEN=ha\n")
    p = _write(tmp_path, "cloud:\n  base_url: https://api.example.com/v1\n  model: m\n")
    cfg = load_config(p, env_file=env)
    assert cfg.cloud.enabled and cfg.cloud.api_key == "sk-test"
    assert cfg.telegram_token == "tg" and cfg.home_assistant.token == "ha"
    assert "sk-test" not in repr(cfg)  # секреты не попадают в логи через repr


def test_cloud_disabled_without_key(tmp_path):
    p = _write(tmp_path, "cloud:\n  base_url: https://api.example.com/v1\n  model: m\n")
    assert not load_config(p, env_file=tmp_path / "none.env").cloud.enabled


@pytest.mark.parametrize(
    "text",
    [
        "router:\n  mode: cloud_only\n",
        "services: [calendar, telepathy]\n",
        "home_assistant:\n  mode: fake\n",
        "llm:\n  local_model: ''\n",
        "embeddings:\n  backend: chroma_default\n",
    ],
)
def test_invalid_values_rejected(tmp_path, text):
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, text), env_file=tmp_path / "none.env")


def test_example_config_loads():
    cfg = load_config(BASE_DIR / "config.example.yaml", env_file=BASE_DIR / "nonexistent.env")
    assert cfg.router_mode == "hybrid"
