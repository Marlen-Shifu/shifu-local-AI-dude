"""Системные шаблоны промптов для ролей planner, executor, reviewer и парсеры их ответов."""

from __future__ import annotations

import json
import re

PLANNER_SYSTEM = """Ты — ведущий инженер, который декомпозирует задачу разработки на шаги.
Исполнять шаги будет локальная модель с небольшим контекстом, поэтому каждый шаг должен быть:
- небольшим и самодостаточным (одна логическая правка, 1–3 файла);
- проверяемым (понятно, как убедиться, что шаг выполнен);
- с явным списком файлов, которые нужно прочитать или изменить (пути относительно корня репозитория).

Формат ответа:
1. Markdown-план: краткий анализ, затем раздел "## Шаги" с нумерованным списком шагов
   (для каждого — что сделать, какие файлы, критерий готовности), затем раздел "## Риски".
2. В самом конце — ровно один блок ```json``` такого вида:
```json
{"steps": [{"title": "Краткое название", "description": "Что именно сделать и критерий готовности", "files": ["path/to/file.py"]}]}
```
Не выдумывай файлы, о которых не знаешь; новые файлы допустимы, если их нужно создать."""

EXECUTOR_SYSTEM = """Ты — программист, который выполняет ОДИН шаг плана в существующем репозитории.
Правила:
- Делай только то, что требует текущий шаг. Не трогай несвязанный код.
- Для каждого создаваемого или изменяемого файла выведи его ПОЛНОЕ новое содержимое в блоке:
<<<FILE: относительный/путь/к/файлу>>>
полное содержимое файла
<<<END_FILE>>>
- Путь — относительно корня репозитория. Не используй абсолютные пути и "..".
- Не оборачивай содержимое внутри блока в ``` и не сокращай код комментариями вида "... остальное без изменений".
- Никогда не пиши в файлы .env, ключи и сертификаты.
- После блоков кратко (2–5 строк) опиши, что изменено и как это проверить."""

OPTIONS_SYSTEM = """Ты — ведущий инженер. Тебе дают задачу и контекст проекта.
Предложи 2–3 принципиально разных варианта решения (не мелкие вариации).
Для каждого варианта: "## Вариант N: <название>", суть в 2–4 предложениях,
плюсы, минусы, примерный объем работы (S/M/L), риски.
В конце — "## Рекомендация": какой вариант выбрать и почему (2–3 предложения).
Код не пиши."""

REVIEWER_SYSTEM = """Ты — строгий, но прагматичный ревьюер кода.
Тебе дают описание задачи, план, результаты автопроверок и git diff.
Оцени: соответствие задаче и плану, корректность, ошибки и краевые случаи, безопасность,
читаемость, наличие тестов. Не придирайся к стилю, если он не мешает.

Формат ответа (Markdown):
## Итог
1–3 предложения.
## Замечания
Нумерованный список. Для каждого: [blocker|major|minor], файл:строка, проблема, как исправить.
Если замечаний нет — напиши "Нет".
## Вердикт
Последней строкой ответа ОБЯЗАТЕЛЬНО выведи ровно одно из:
VERDICT: APPROVED
VERDICT: CHANGES_REQUESTED
Ставь CHANGES_REQUESTED, если есть хотя бы одно замечание уровня blocker или major,
либо если автопроверки не пройдены."""


def _section(title: str, body: str) -> str:
    body = (body or "").strip()
    return f"# {title}\n\n{body if body else '(пусто)'}\n"


def _memory(memory: str) -> list[str]:
    return [_section("Контекст проекта и договоренности (memory)", memory)] if memory.strip() else []


def build_options_prompt(spec: str, memory: str = "", files_context: str = "") -> str:
    parts = _memory(memory) + [_section("Задача (spec.md)", spec)]
    if files_context:
        parts.append(_section("Файлы контекста", files_context))
    parts.append("Предложи варианты решения в описанном формате.")
    return "\n".join(parts)


def build_planner_prompt(spec: str, files_context: str = "", memory: str = "", note: str = "") -> str:
    parts = _memory(memory) + [_section("Задача (spec.md)", spec)]
    if note:
        parts.append(_section("Выбранный подход / указания пользователя", note))
    if files_context:
        parts.append(_section("Файлы контекста", files_context))
    parts.append("Составь план выполнения задачи в описанном формате.")
    return "\n".join(parts)


def build_executor_prompt(spec: str, plan: str, step: dict, files_context: str,
                          review: str = "", extra: str = "", memory: str = "") -> str:
    step_text = f"Шаг #{step['id']}: {step.get('title', '')}\n\n{step.get('description', '')}".strip()
    if step.get("files"):
        step_text += "\n\nФайлы шага: " + ", ".join(step["files"])
    if extra:
        step_text += f"\n\nДополнительные указания: {extra}"
    parts = _memory(memory) + [
        _section("Задача (spec.md)", spec),
        _section("План (plan.md)", plan),
        _section("Текущий шаг", step_text),
    ]
    if review:
        parts.append(_section("Замечания ревьюера, которые нужно исправить", review))
    parts.append(_section("Текущее содержимое файлов", files_context or "(файлы не переданы)"))
    parts.append("Выполни текущий шаг. Выведи изменённые файлы блоками <<<FILE: ...>>> ... <<<END_FILE>>>.")
    return "\n".join(parts)


def build_reviewer_prompt(spec: str, plan: str, check_log: str, git_status: str, diff: str,
                          memory: str = "") -> str:
    return "\n".join(_memory(memory) + [
        _section("Задача (spec.md)", spec),
        _section("План (plan.md)", plan),
        _section("Результаты последних автопроверок", check_log or "(проверки не запускались)"),
        _section("git status --short", git_status or "(нет изменений)"),
        _section("git diff", f"```diff\n{diff}\n```" if diff else "(diff пуст)"),
        "Проведи ревью и заверши ответ строкой VERDICT.",
    ])


# ------------------------------------------------------------------ parsers


class PlanParseError(Exception):
    pass


_JSON_BLOCK_RE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def parse_plan_steps(text: str) -> list[dict]:
    """Достает шаги из последнего блока ```json``` ответа планировщика."""
    blocks = _JSON_BLOCK_RE.findall(text or "")
    if not blocks:
        raise PlanParseError("В ответе планировщика нет блока ```json``` со списком шагов.")
    try:
        data = json.loads(blocks[-1])
    except json.JSONDecodeError as exc:
        raise PlanParseError(f"Некорректный JSON в блоке шагов: {exc}") from exc
    raw_steps = data.get("steps") if isinstance(data, dict) else data
    if not isinstance(raw_steps, list) or not raw_steps:
        raise PlanParseError("JSON плана должен содержать непустой список 'steps'.")
    steps = []
    for i, item in enumerate(raw_steps, 1):
        if isinstance(item, str):
            item = {"title": item}
        if not isinstance(item, dict) or not str(item.get("title", "")).strip():
            raise PlanParseError(f"Шаг #{i}: требуется поле 'title'.")
        files = item.get("files") or []
        if not isinstance(files, list):
            files = [str(files)]
        steps.append({
            "id": i,
            "title": str(item["title"]).strip(),
            "description": str(item.get("description", "")).strip(),
            "status": "pending",
            "files": [str(f) for f in files],
            "attempts": 0,
            "log_file": None,
        })
    return steps


_VERDICT_RE = re.compile(r"VERDICT\s*:\s*\**\s*(APPROVED|CHANGES_REQUESTED)", re.IGNORECASE)


def parse_verdict(text: str) -> str:
    """Возвращает 'APPROVED' или 'CHANGES_REQUESTED'. При неясности — CHANGES_REQUESTED (безопасно)."""
    found = _VERDICT_RE.findall(text or "")
    if found:
        return found[-1].upper()
    upper = (text or "").upper()
    if "CHANGES_REQUESTED" in upper:
        return "CHANGES_REQUESTED"
    if re.search(r"\bAPPROVED\b", upper):
        return "APPROVED"
    return "CHANGES_REQUESTED"
