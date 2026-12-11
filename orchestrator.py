#!/usr/bin/env python3
"""task-orchestrator: локальный CLI-оркестратор разработки (planner → executor → checks → reviewer)."""

from __future__ import annotations

import sys

if sys.version_info < (3, 11):  # noqa: E402
    sys.exit("Нужен Python 3.11+ (сейчас %d.%d). macOS: brew install python@3.12" % sys.version_info[:2])

import argparse
import signal
import sys
import threading
from pathlib import Path

import config as cfgmod
import git_utils
import prompts
import runner
import storage
from llm_client import LLMClient, LLMError, LLMResponse
from storage import SecurityError, StorageError, TaskStorage

EXIT_OK = 0
EXIT_ERROR = 1


class CommandError(Exception):
    """Ошибка выполнения команды: печатается в stderr, код выхода 1."""


def info(msg: str) -> None:
    print(msg)


def warn(msg: str) -> None:
    print(f"warning: {msg}", file=sys.stderr)


# ------------------------------------------------------------------ helpers


def call_llm(role: str, cfg: dict, system: str, user: str) -> LLMResponse:
    role_cfg = cfg["roles"][role]
    client = LLMClient(role, role_cfg, timeout=cfg["timeouts"]["llm_seconds"])
    info(f"→ {role}: {role_cfg['provider']} / {role_cfg['model']} ...")
    return client.complete(system, user)


def write_llm_log(path: Path, role: str, role_cfg: dict, system: str, user: str,
                  resp: LLMResponse | None, error: str | None = None, extra: str = "") -> None:
    lines = [
        f"# {role} — {storage.utc_now()}",
        "",
        f"- provider: `{role_cfg['provider']}`",
        f"- model: `{role_cfg['model']}`",
    ]
    if resp is not None:
        lines += [
            f"- prompt_tokens: {resp.prompt_tokens}",
            f"- completion_tokens: {resp.completion_tokens}",
            f"- stop_reason: {resp.stop_reason}",
        ]
    if extra:
        lines += ["", extra.strip()]
    lines += ["", "## System prompt", "", system, "", "## User prompt", "", user, "", "## Response", ""]
    lines.append(resp.text if resp is not None else f"(ошибка) {error}")
    storage.atomic_write_text(path, "\n".join(lines).rstrip() + "\n")


def gather_files(root: Path, cfg: dict, files: list[str]) -> storage.ContextResult:
    ctx = storage.collect_context(root, files, cfg["context"])
    for path, reason in ctx.skipped:
        if reason == "файл не существует":
            info(f"  новый файл (будет создан): {path}")
        else:
            warn(f"файл пропущен: {path} ({reason})")
    for path in ctx.truncated:
        warn(f"файл усечен: {path}")
    return ctx


# ------------------------------------------------------------------ commands


def cmd_init(args, root: Path) -> int:
    try:
        path = cfgmod.init_config(root, force=args.force)
    except cfgmod.ConfigError as exc:
        raise CommandError(str(exc)) from exc
    storage.ensure_memory(root)
    info(f"Создан {path}")
    info(f"Память проекта: {storage.memory_path(root)} — опишите проект, она попадет в каждый запрос.")
    return EXIT_OK


def do_plan(st: TaskStorage, cfg: dict, files: list[str], note: str = "") -> list[dict]:
    """Вызов planner: лог plan_NNN.md, plan.md, шаги в state.json, статус planned."""
    spec = st.read_spec()
    if not spec.strip():
        raise CommandError(f"spec.md задачи {st.task_id} пуст.")
    ctx = gather_files(st.root, cfg, files or [])
    user = prompts.build_planner_prompt(spec, ctx.text, storage.load_memory(st.root), note)
    _, log_path = st.next_log_path("plan", "md")
    role_cfg = cfg["roles"]["planner"]
    try:
        resp = call_llm("planner", cfg, prompts.PLANNER_SYSTEM, user)
    except LLMError as exc:
        write_llm_log(log_path, "planner", role_cfg, prompts.PLANNER_SYSTEM, user, None, str(exc))
        raise

    write_llm_log(log_path, "planner", role_cfg, prompts.PLANNER_SYSTEM, user, resp)
    state = st.load_state()
    storage.add_usage(state, "planner", resp.prompt_tokens, resp.completion_tokens, role_cfg)
    try:
        steps = prompts.parse_plan_steps(resp.text)
    except prompts.PlanParseError as exc:
        st.save_state(state)  # токены учитываем, даже если план не распарсился
        raise CommandError(f"{exc} Сырой ответ: {st.rel(log_path)}") from exc

    st.write_plan(resp.text)
    state["steps"] = steps
    storage.set_status(state, "planned")
    st.save_state(state)
    info(f"План сохранен: {st.rel(st.plan_path)} ({len(steps)} шаг(ов)), лог: {st.rel(log_path)}")
    for s in steps:
        info(f"  {s['id']}. {s['title']}")
    return steps


PLAN_TEMPLATE = """# План задачи {task_id}

## Шаги
1. ...

## Риски
- ...
"""


def cmd_new(args, root: Path) -> int:
    st = TaskStorage(root, args.task or storage.next_task_id(root))
    if args.spec_file:
        spec_path = Path(args.spec_file)
        if not spec_path.is_file():
            raise CommandError(f"Файл спецификации не найден: {spec_path}")
        spec = spec_path.read_text(encoding="utf-8")
    else:
        spec = args.spec
    if not spec or not spec.strip():
        raise CommandError("Описание задачи пустое.")

    cfg = None if args.no_plan else cfgmod.load_config(root)  # проверяем конфиг до создания задачи
    state = st.create()
    st.write_spec(spec)
    state["title"] = (args.title or spec.strip().splitlines()[0]).strip()[:120]
    st.save_state(state)
    info(f"Создана задача {st.task_id}: {st.rel(st.dir)}")

    if args.no_plan:
        st.write_plan(PLAN_TEMPLATE.format(task_id=st.task_id))
        info("План не запрашивался (--no-plan): статус created. Используйте `run --desc` или `plan`.")
        return EXIT_OK
    do_plan(st, cfg, [])
    return EXIT_OK


def cmd_plan(args, root: Path) -> int:
    st = TaskStorage(root, args.task)
    st.require()
    cfg = cfgmod.load_config(root)
    do_plan(st, cfg, args.files or [], args.note or "")
    return EXIT_OK


def cmd_options(args, root: Path) -> int:
    st = TaskStorage(root, args.task)
    st.require()
    cfg = cfgmod.load_config(root)
    ctx = gather_files(root, cfg, args.files or [])
    user = prompts.build_options_prompt(st.read_spec(), storage.load_memory(root), ctx.text)
    _, log_path = st.next_log_path("options", "md")
    role_cfg = cfg["roles"]["planner"]
    try:
        resp = call_llm("planner", cfg, prompts.OPTIONS_SYSTEM, user)
    except LLMError as exc:
        write_llm_log(log_path, "planner", role_cfg, prompts.OPTIONS_SYSTEM, user, None, str(exc))
        raise
    write_llm_log(log_path, "planner", role_cfg, prompts.OPTIONS_SYSTEM, user, resp)
    storage.atomic_write_text(st.options_path, resp.text.rstrip() + "\n")
    state = st.load_state()
    storage.add_usage(state, "planner", resp.prompt_tokens, resp.completion_tokens, role_cfg)
    st.save_state(state)
    info(resp.text)
    info(f"\nВарианты сохранены: {st.rel(st.options_path)}. Выберите и запустите: plan --task {st.task_id} --note \"Вариант N ...\"")
    return EXIT_OK


def select_step(state: dict, step_no: int | None, desc: str | None, files: list[str] | None) -> dict:
    steps = state.setdefault("steps", [])
    if step_no is not None:
        for s in steps:
            if s["id"] == step_no:
                return s
        raise CommandError(f"Шаг #{step_no} не найден в state.json.")
    if desc:
        step = {
            "id": max((s["id"] for s in steps), default=0) + 1,
            "title": desc.strip().splitlines()[0][:80],
            "description": desc.strip(),
            "status": "pending",
            "files": list(files or []),
            "attempts": 0,
            "log_file": None,
            "adhoc": True,
        }
        steps.append(step)
        return step
    for s in steps:
        if s["status"] in ("pending", "failed"):
            return s
    raise CommandError("Нет шагов в статусе pending/failed. Укажите --step N или --desc \"...\".")


def cmd_run(args, root: Path) -> int:
    if getattr(args, "all", False):
        return run_all(args, root)
    return run_one(args, root)


def run_all(args, root: Path) -> int:
    """Выполняет все шаги pending/failed подряд с --apply, затем check. Стоп на первой ошибке."""
    st = TaskStorage(root, args.task)
    st.require()
    if args.step is not None or args.desc:
        raise CommandError("--all нельзя сочетать с --step/--desc.")
    args.apply = True
    done_ids: set[int] = set()
    while True:
        state = st.load_state()
        todo = [s for s in state.get("steps", []) if s["status"] in ("pending", "failed") and s["id"] not in done_ids]
        if not todo:
            break
        args.step = todo[0]["id"]
        done_ids.add(args.step)
        code = run_one(args, root)
        if code != EXIT_OK:
            info(f"Остановка: шаг #{args.step} завершился ошибкой.")
            return code
    if not done_ids:
        raise CommandError("Нет шагов в статусе pending/failed.")
    info("Все шаги выполнены, запускаю проверки.")
    return cmd_check(args, root)


def run_one(args, root: Path) -> int:
    st = TaskStorage(root, args.task)
    st.require()
    cfg = cfgmod.load_config(root)
    state = st.load_state()
    prev_status = state["status"]

    step = select_step(state, args.step, args.desc, args.files)
    extra = args.desc if (args.step is not None and args.desc) else ""
    files = args.files if args.files else step.get("files", [])
    ctx = gather_files(root, cfg, files)

    review = st.last_review() if prev_status == "changes_requested" else ""
    user = prompts.build_executor_prompt(st.read_spec(), st.read_plan(), step, ctx.text, review, extra,
                                         storage.load_memory(root))

    step["status"] = "in_progress"
    step["attempts"] = int(step.get("attempts", 0)) + 1
    _, log_path = st.next_log_path("step", "md")
    step["log_file"] = st.rel(log_path)
    storage.set_status(state, "in_progress")
    st.save_state(state)

    role_cfg = cfg["roles"]["executor"]
    info(f"Шаг #{step['id']}: {step['title']} (попытка {step['attempts']})")
    try:
        resp = call_llm("executor", cfg, prompts.EXECUTOR_SYSTEM, user)
    except (LLMError, KeyboardInterrupt) as exc:
        write_llm_log(log_path, "executor", role_cfg, prompts.EXECUTOR_SYSTEM, user, None, str(exc) or "прервано")
        step["status"] = "failed"
        st.save_state(state)
        raise

    storage.add_usage(state, "executor", resp.prompt_tokens, resp.completion_tokens, role_cfg)
    apply_note = ""
    exit_code = EXIT_OK
    if args.apply:
        blocks = storage.parse_file_blocks(resp.text)
        if not blocks:
            step["status"] = "failed"
            apply_note = "**--apply:** в ответе нет блоков <<<FILE: ...>>>."
            exit_code = EXIT_ERROR
            print(f"error: модель не вернула блоков <<<FILE: ...>>>; см. {st.rel(log_path)}", file=sys.stderr)
        else:
            try:
                written = storage.apply_file_blocks(root, blocks, cfg["context"]["ignore_patterns"])
            except SecurityError as exc:
                step["status"] = "failed"
                apply_note = f"**--apply заблокирован:** {exc}"
                exit_code = EXIT_ERROR
                print(f"error: {exc} (ни один файл не записан)", file=sys.stderr)
            else:
                step["status"] = "done"
                step["applied_files"] = written
                apply_note = "**Записаны файлы:** " + ", ".join(written)
                for w in written:
                    info(f"  записан {w}")
    else:
        apply_note = "Ответ не применен (запуск без --apply)."
        info("Изменения не применены (нет --apply). Ответ модели: " + st.rel(log_path))

    write_llm_log(log_path, "executor", role_cfg, prompts.EXECUTOR_SYSTEM, user, resp, extra=apply_note)
    st.save_state(state)
    info(f"Статус шага: {step['status']}; лог: {st.rel(log_path)}; "
         f"токены: {resp.prompt_tokens}+{resp.completion_tokens}")
    return exit_code


def cmd_check(args, root: Path) -> int:
    st = TaskStorage(root, args.task)
    st.require()
    cfg = cfgmod.load_config(root)
    commands = cfg["checks"]
    if not commands:
        warn("в config.json нет команд проверки ('checks'); проверка считается пройденной.")

    def report(r: runner.CheckResult) -> None:
        mark = "OK  " if r.passed else ("TIME" if r.timed_out else "FAIL")
        info(f"  [{mark}] {r.command} (exit {r.returncode}, {r.duration:.1f}s)")

    info(f"Запуск проверок ({len(commands)}):")
    results = runner.run_checks(commands, root, cfg["timeouts"]["check_seconds"], on_result=report)
    passed = all(r.passed for r in results)

    run_id, log_path = st.next_log_path("check", "log")
    ts = storage.utc_now()
    storage.atomic_write_text(log_path, runner.format_check_log(results, ts))

    state = st.load_state()
    state.setdefault("checks", []).append({
        "run_id": run_id,
        "timestamp": ts,
        "passed": passed,
        "log_file": st.rel(log_path),
    })
    storage.set_status(state, "ready_for_review" if passed else "checks_failed")
    st.save_state(state)
    info(f"Проверки {'пройдены' if passed else 'НЕ пройдены'}: статус {state['status']}, лог: {st.rel(log_path)}")
    return EXIT_OK if passed else EXIT_ERROR


def cmd_review(args, root: Path) -> int:
    st = TaskStorage(root, args.task)
    st.require()
    cfg = cfgmod.load_config(root)
    if not git_utils.git_available():
        raise CommandError("git не найден в PATH: review требует git diff.")
    if not git_utils.is_git_repo(root):
        raise CommandError(f"{root} не является git-репозиторием: review требует git diff.")

    patterns = cfg["context"]["ignore_patterns"]
    max_total = cfg["context"]["max_total_chars"]
    try:
        diff = git_utils.get_diff(root, args.base, patterns, cfg["context"]["max_file_chars"])
        status = git_utils.get_status(root, patterns)
    except git_utils.GitError as exc:
        raise CommandError(str(exc)) from exc
    if not diff.strip():
        warn("git diff пуст — ревьюеру нечего проверять.")
    if len(diff) > max_total:
        warn(f"diff усечен до {max_total} символов (context.max_total_chars).")
        diff = diff[:max_total] + "\n... [diff усечен]"

    check_log = ""
    last_check = st.latest_log("check", "log")
    if last_check:
        check_log = last_check.read_text(encoding="utf-8", errors="replace")[-cfg["context"]["max_file_chars"]:]

    user = prompts.build_reviewer_prompt(st.read_spec(), st.read_plan(), check_log, status, diff,
                                         storage.load_memory(root))
    review_id, log_path = st.next_log_path("review", "md")
    role_cfg = cfg["roles"]["reviewer"]
    try:
        resp = call_llm("reviewer", cfg, prompts.REVIEWER_SYSTEM, user)
    except LLMError as exc:
        write_llm_log(log_path, "reviewer", role_cfg, prompts.REVIEWER_SYSTEM, user, None, str(exc))
        raise
    write_llm_log(log_path, "reviewer", role_cfg, prompts.REVIEWER_SYSTEM, user, resp)

    verdict = prompts.parse_verdict(resp.text)
    st.append_review(review_id, verdict, resp.text)

    state = st.load_state()
    storage.add_usage(state, "reviewer", resp.prompt_tokens, resp.completion_tokens, role_cfg)
    state.setdefault("reviews", []).append({
        "review_id": review_id,
        "timestamp": storage.utc_now(),
        "verdict": verdict.lower(),
        "log_file": st.rel(log_path),
    })
    storage.set_status(state, "done" if verdict == "APPROVED" else "changes_requested")
    st.save_state(state)
    info(f"Вердикт: {verdict} → статус {state['status']}. Отчет: {st.rel(st.review_path)}")
    return EXIT_OK


# ------------------------------------------------------------------ status


def _totals(state: dict) -> tuple[int, float]:
    tokens, cost = 0, 0.0
    for u in (state.get("usage") or {}).values():
        tokens += int(u.get("prompt_tokens", 0)) + int(u.get("completion_tokens", 0))
        cost += float(u.get("estimated_cost_usd", 0.0))
    return tokens, cost


def _table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    fmt = lambda r: "  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip()  # noqa: E731
    return "\n".join([fmt(headers), fmt(["-" * w for w in widths]), *map(fmt, rows)])


def cmd_status(args, root: Path) -> int:
    if args.task:
        st = TaskStorage(root, args.task)
        state = st.load_state()
        steps = state.get("steps", [])
        done = sum(1 for s in steps if s["status"] == "done")
        info(f"Задача:   {state['task_id']} — {state.get('title', '')}")
        info(f"Статус:   {state['status']}")
        info(f"Создана:  {state.get('created_at')}   обновлена: {state.get('updated_at')}")
        info(f"Шаги:     {done}/{len(steps)} выполнено")
        if steps:
            info(_table(["#", "статус", "попыток", "шаг", "файлы"], [
                [s["id"], s["status"], s.get("attempts", 0), s["title"], ", ".join(s.get("files", []))]
                for s in steps
            ]))
        checks = state.get("checks", [])
        if checks:
            c = checks[-1]
            info(f"Проверка: #{c['run_id']} {c['timestamp']} — {'passed' if c['passed'] else 'FAILED'} ({c['log_file']})")
        else:
            info("Проверка: не запускалась")
        reviews = state.get("reviews", [])
        if reviews:
            r = reviews[-1]
            info(f"Ревью:    #{r['review_id']} {r['timestamp']} — {r['verdict']} ({r['log_file']})")
        else:
            info("Ревью:    не проводилось")
        usage = state.get("usage", {})
        rows = [[role, u.get("prompt_tokens", 0), u.get("completion_tokens", 0),
                 f"{u.get('estimated_cost_usd', 0.0):.4f}"] for role, u in usage.items()]
        tokens, cost = _totals(state)
        rows.append(["ИТОГО", "", tokens, f"{cost:.4f}"])
        info("")
        info(_table(["роль", "prompt", "completion", "USD"], rows))
        return EXIT_OK

    ids = storage.list_task_ids(root)
    if not ids:
        info("Задач нет. Создайте: python orchestrator.py new --task TASK-001 --spec \"...\"")
        return EXIT_OK
    rows = []
    for tid in ids:
        try:
            state = TaskStorage(root, tid).load_state()
        except StorageError as exc:
            rows.append([tid, "ERROR", "-", "-", str(exc)[:40]])
            continue
        steps = state.get("steps", [])
        done = sum(1 for s in steps if s["status"] == "done")
        tokens, cost = _totals(state)
        rows.append([tid, state.get("status", "?"), f"{done}/{len(steps)}", tokens, f"{cost:.4f}",
                     state.get("title", "")[:50]])
    info(_table(["TASK_ID", "статус", "шаги", "токены", "USD", "название"], rows))
    return EXIT_OK


# ------------------------------------------------------------------ CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="orchestrator.py",
        description="Локальный CLI-оркестратор: planner → executor → check → reviewer.",
    )
    p.add_argument("-C", "--root", default=None,
                   help="корень рабочего репозитория (по умолчанию — текущий каталог)")
    sub = p.add_subparsers(dest="command", metavar="<command>", required=True)

    s = sub.add_parser("init", help="создать .ai-tasks/config.json", description="Создать .ai-tasks/config.json со значениями по умолчанию.")
    s.add_argument("--force", action="store_true", help="перезаписать существующий config.json")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("new", help="создать задачу (и запросить план)", description="Создать задачу и (по умолчанию) получить план от planner.")
    s.add_argument("--task", help="ID задачи: [A-Za-z0-9_-]+ (по умолчанию — следующий TASK-NNN)")
    s.add_argument("--title", help="короткое название тикета (по умолчанию — первая строка описания)")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--spec", help="текст описания задачи")
    g.add_argument("--spec-file", help="файл с описанием задачи")
    s.add_argument("--no-plan", action="store_true", help="не вызывать planner; создать шаблон plan.md")
    s.set_defaults(func=cmd_new)

    s = sub.add_parser("plan", help="(пере)построить план задачи", description="Вызвать planner и перезаписать plan.md и шаги.")
    s.add_argument("--task", required=True)
    s.add_argument("--files", nargs="+", metavar="FILE", help="файлы/каталоги контекста")
    s.add_argument("--note", help="выбранный вариант решения или указания для планировщика")
    s.set_defaults(func=cmd_plan)

    s = sub.add_parser("options", help="варианты решения от planner", description="Попросить planner предложить 2–3 варианта решения с плюсами и минусами.")
    s.add_argument("--task", required=True)
    s.add_argument("--files", nargs="+", metavar="FILE", help="файлы/каталоги контекста")
    s.set_defaults(func=cmd_options)

    s = sub.add_parser("run", help="выполнить шаг через executor", description="Выполнить шаг плана (или разовый шаг) моделью executor.")
    s.add_argument("--task", required=True)
    s.add_argument("--step", type=int, help="номер шага (по умолчанию — первый pending/failed)")
    s.add_argument("--desc", help="описание разового шага (или доп. указания при --step)")
    s.add_argument("--files", nargs="+", metavar="FILE", help="файлы контекста (вместо files шага)")
    s.add_argument("--apply", action="store_true", help="записать на диск файлы из блоков <<<FILE: ...>>>")
    s.add_argument("--all", action="store_true", help="выполнить все оставшиеся шаги подряд (с --apply), затем check")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("check", help="запустить команды проверки", description="Последовательно выполнить команды 'checks' из config.json.")
    s.add_argument("--task", required=True)
    s.set_defaults(func=cmd_check)

    s = sub.add_parser("review", help="ревью git diff моделью reviewer", description="Отправить git diff и результаты проверок на ревью.")
    s.add_argument("--task", required=True)
    s.add_argument("--base", help="git ref для сравнения (по умолчанию HEAD + незакоммиченные изменения)")
    s.set_defaults(func=cmd_review)

    s = sub.add_parser("status", help="сводка по задачам", description="Таблица всех задач или детальная сводка по одной.")
    s.add_argument("--task")
    s.set_defaults(func=cmd_status)
    return p


def _on_sigterm(signum, frame):
    raise KeyboardInterrupt


LOCKED_COMMANDS = {"plan", "options", "run", "check", "review"}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows-консоль и кириллица
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _on_sigterm)  # «Стоп» в интерфейсе → корректное завершение
    args = build_parser().parse_args(argv)
    root = Path(args.root).resolve() if args.root else Path.cwd().resolve()
    try:
        task = getattr(args, "task", None)
        if args.command in LOCKED_COMMANDS and task:
            st = TaskStorage(root, task)
            st.require()
            with storage.TaskLock(st):
                return args.func(args, root)
        return args.func(args, root)
    except (CommandError, cfgmod.ConfigError, StorageError, LLMError, SecurityError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        print("Прервано.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
