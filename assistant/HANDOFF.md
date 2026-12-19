# Передача работы: состояние на конец облачной сессии

Ветка: `claude/assistant-skeleton`. ТЗ: `../TZ.md` (актуальная версия, MLX + Qwen, контрольные точки).

## Готово
- Каталог `assistant/` со структурой из раздела 2 (часть каталогов пока пустые).
- `config.py`, `config.example.yaml`, `.env.example`: локальная модель — `mlx_lm.server`
  (`llm.base_url`, `llm.local_model`, `llm.chat_template_kwargs`), эмбеддинги `BAAI/bge-m3`
  локально (`embeddings`), облако — любой OpenAI-совместимый API, секреты только в `.env`.
- `core/llm.py`: `LocalClient` (MLX) и `CloudClient` на одном протоколе, повтор при сетевой ошибке,
  `strip_thinking`, запасной разбор `<tool_call>` из текста (`parse_text_tool_calls`, форматы Qwen2.5/3
  и Qwen3-Coder), `probe_tools()` — явная проверка, что модель вызывает инструменты; `ScriptedLLM` — заглушка.
- `main.py --check`: список моделей сервера и пробный вызов инструмента.
- Тесты: 41 проходят, 2 smoke-теста с реальным `mlx_lm.server` пропускаются, если сервер не запущен.

## Проверено по исходникам (не реальным запуском!)
`mlx-lm` 0.32.2, `server.py` + `tokenizer_utils.py`:
- для Qwen2.5/Qwen3 сервер выбирает разборщик `json_tools`, для Qwen3-Coder — `qwen3_coder`,
  и возвращает структурированные `tool_calls` (arguments — JSON-строка);
- если модель не поддерживает tools, сервер не возвращает ошибку, а только пишет предупреждение в лог;
- если JSON вызова испорчен, сервер молча отбрасывает вызов;
- `chat_template_kwargs` принимается в теле запроса (так отключаются «размышления» Qwen3).

## Первое, что сделать на Маке
```bash
cd assistant && python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
cp config.example.yaml config.yaml   # вписать свою модель Qwen в llm.local_model
mlx_lm.server --model <ваша Qwen> --port 8080   # в отдельном терминале
python main.py --check
python -m pytest -q
python -m pytest tests/test_mlx_smoke.py -v -s   # покажет, как пришёл вызов: structured или text
```

## Осталось до контрольной точки 1
1. `experiment/tasks.json` — **файла нет**; по ТЗ он уже существует у пользователя, взять как есть.
2. `services/common.py` (общая SQLite, часовой пояс), `shopping_srv.py`, `reminders_srv.py`,
   `home_srv.py` + `mock_home.json` (`list_devices` через REST или mock) — на `MCPServer` из `mcp` 2.4.0.
3. `core/registry.py` — запуск серверов через `mcp.Client(StdioServerParameters(...))`; дочерний
   процесс не наследует окружение, путь к БД передавать через `env=`.
4. `core/security.py` — существование инструмента, JSON Schema, классы действий, журнал `audit`.
5. `core/agent.py` — цикл ReAct, `MAX_STEPS = 8`, колбэк `confirm`.
6. `core/router.py` — правила ru/kk + классификатор, режимы C/L/H, тесты.
7. Заглушки с TODO: `calendar_srv`, `expenses_srv`, `memory/*`, `interface/*`, `experiment/run.py`, `report.py`.
8. `main.py --ask "Добавь молоко в список покупок"` — проверка на реальной Qwen, что строка появилась в SQLite.

## Объединение с оркестратором
Предложено: `assistant/` — отдельный пакет со своими зависимостями (оркестратор остаётся на стандартной
библиотеке). Один `mlx_lm.server` на оба приложения (две копии Qwen в 32 ГБ не поместятся) — запускать через
`local_model.py` оркестратора. Позже оркестратор становится одним из инструментов ассистента.
