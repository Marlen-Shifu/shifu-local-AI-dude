# task-orchestrator

Локальный CLI-оркестратор: **planner** (Claude) → **executor** (локальная модель через Ollama / LM Studio / vLLM) → **check** (тесты/линтеры) → **reviewer** (Claude). Только стандартная библиотека Python 3.11+.

## Быстрый старт

```bash
cd /path/to/your/repo
python /path/to/task-orchestrator/orchestrator.py init
export ANTHROPIC_API_KEY=...        # для planner/reviewer
python orchestrator.py new --task TASK-001 --spec "Добавить валидацию email"
python orchestrator.py run --task TASK-001 --apply
python orchestrator.py check --task TASK-001
python orchestrator.py review --task TASK-001
python orchestrator.py status
```

Полностью офлайн: `new --no-plan` → `run --desc "..." --apply` → `check` → `status`.

Тесты: `python -m unittest discover -s tests`

## Заметки
- Для Claude по умолчанию `temperature: null`: у текущих моделей Claude параметры сэмплирования отклоняются API (400).
- Текст из ответа Anthropic берется из всех блоков `type: "text"`, а не слепо из `content[0]` (первым может идти блок thinking).
- Запросы на `localhost`/`127.0.0.1` идут в обход `HTTP(S)_PROXY`.
- Если позже понадобится LiteLLM — поднимите LiteLLM Proxy и укажите его URL как `base_url` с `provider: openai_compatible`; код менять не нужно.
