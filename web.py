#!/usr/bin/env python3
"""Локальный веб-интерфейс task-orchestrator: доска тикетов по всем проектам.

Запуск:  python3 web.py            → откроется http://127.0.0.1:8765
         python3 web.py --port 9000 --no-browser

Сервер слушает только 127.0.0.1. Действия (plan/run/check/review) выполняются
отдельным процессом `orchestrator.py`, их вывод виден в интерфейсе в реальном времени.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import config as cfgmod
import registry
import storage

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
ORCHESTRATOR = APP_DIR / "orchestrator.py"
CSRF_HEADER = "X-Orchestrator"  # нестандартный заголовок: браузер не даст чужому сайту прислать его без CORS

ACTIONS = {
    "options": lambda p: ["options"],
    "plan": lambda p: ["plan"] + (["--note", p["note"]] if p.get("note") else []),
    "run": lambda p: ["run", "--apply"] + (["--step", str(int(p["step"]))] if p.get("step") else [])
    + (["--desc", p["desc"]] if p.get("desc") else []),
    "run_all": lambda p: ["run", "--all"],
    "check": lambda p: ["check"],
    "review": lambda p: ["review"] + (["--base", p["base"]] if p.get("base") else []),
}


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# ------------------------------------------------------------------ jobs


class Job:
    _ids = itertools.count(1)

    def __init__(self, project: dict, task_id: str, action: str, argv: list[str]):
        self.id = next(self._ids)
        self.project_id = project["id"]
        self.task_id = task_id
        self.action = action
        self.argv = argv
        self.output = ""
        self.exit_code: int | None = None
        self.started = time.time()
        self.finished: float | None = None
        self._lock = threading.Lock()

    def append(self, text: str) -> None:
        with self._lock:
            self.output += text

    def to_dict(self) -> dict:
        with self._lock:
            return {
                "id": self.id, "project_id": self.project_id, "task_id": self.task_id,
                "action": self.action, "output": self.output[-20000:], "exit_code": self.exit_code,
                "running": self.exit_code is None, "started": self.started, "finished": self.finished,
            }


class JobManager:
    def __init__(self):
        self.jobs: dict[int, Job] = {}
        self.lock = threading.Lock()

    def running_for(self, project_id: str, task_id: str) -> Job | None:
        with self.lock:
            for job in self.jobs.values():
                if job.project_id == project_id and job.task_id == task_id and job.exit_code is None:
                    return job
        return None

    def start(self, project: dict, task_id: str, action: str, params: dict) -> Job:
        if action not in ACTIONS:
            raise ApiError(f"Неизвестное действие: {action}")
        if self.running_for(project["id"], task_id):
            raise ApiError("По этому тикету уже выполняется действие.", HTTPStatus.CONFLICT)
        argv = [sys.executable, "-u", str(ORCHESTRATOR), "-C", project["path"]] + ACTIONS[action](params)
        argv[5:6] = [argv[5], "--task", task_id]  # подкоманда, затем --task
        job = Job(project, task_id, action, argv)
        with self.lock:
            self.jobs[job.id] = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def _run(self, job: Job) -> None:
        try:
            with subprocess.Popen(
                job.argv, cwd=job.argv[4], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
            ) as proc:
                for line in proc.stdout:
                    job.append(line)
                code = proc.wait()
            job.finished = time.time()
            job.exit_code = code
            return
        except OSError as exc:
            job.append(f"Не удалось запустить: {exc}\n")
            job.exit_code = 1
        job.finished = time.time()

    def get(self, job_id: int) -> Job:
        with self.lock:
            if job_id not in self.jobs:
                raise ApiError("Задание не найдено.", HTTPStatus.NOT_FOUND)
            return self.jobs[job_id]


JOBS = JobManager()


# ------------------------------------------------------------------ data helpers


def task_summary(state: dict) -> dict:
    steps = state.get("steps", [])
    usage = state.get("usage", {})
    return {
        "task_id": state["task_id"],
        "title": state.get("title") or state["task_id"],
        "status": state.get("status"),
        "steps_done": sum(1 for s in steps if s["status"] == "done"),
        "steps_total": len(steps),
        "cost_usd": round(sum(float(u.get("estimated_cost_usd", 0)) for u in usage.values()), 4),
        "tokens": sum(int(u.get("prompt_tokens", 0)) + int(u.get("completion_tokens", 0)) for u in usage.values()),
        "updated_at": state.get("updated_at"),
    }


def list_tasks(project: dict) -> list[dict]:
    root = Path(project["path"])
    out = []
    for tid in storage.list_task_ids(root):
        try:
            out.append(task_summary(storage.TaskStorage(root, tid).load_state()))
        except storage.StorageError:
            continue
    return out


def task_detail(project: dict, task_id: str) -> dict:
    st = storage.TaskStorage(Path(project["path"]), task_id)
    if not st.exists():
        raise ApiError("Тикет не найден.", HTTPStatus.NOT_FOUND)
    state = st.load_state()
    logs = sorted(p.name for p in st.logs_dir.iterdir()) if st.logs_dir.exists() else []
    job = JOBS.running_for(project["id"], task_id)
    return {
        "summary": task_summary(state),
        "state": state,
        "spec": st.read_spec(),
        "plan": st.read_plan(),
        "options": st._read(st.options_path),
        "review": st._read(st.review_path),
        "logs": logs,
        "running_job": job.to_dict() if job else None,
    }


def read_log(project: dict, task_id: str, name: str) -> str:
    st = storage.TaskStorage(Path(project["path"]), task_id)
    if "/" in name or "\\" in name or name.startswith("."):
        raise ApiError("Некорректное имя лога.")
    path = st.logs_dir / name
    if not path.is_file():
        raise ApiError("Лог не найден.", HTTPStatus.NOT_FOUND)
    return path.read_text(encoding="utf-8", errors="replace")


# ------------------------------------------------------------------ HTTP


class Handler(BaseHTTPRequestHandler):
    server_version = "task-orchestrator"
    allowed_hosts: set[str] = set()

    def log_message(self, fmt, *args):  # тихий лог
        pass

    # --- utils
    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, status: int = 200) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > 2_000_000:
            raise ApiError("Слишком большой запрос.")
        if not length:
            return {}
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiError(f"Некорректный JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ApiError("Ожидается JSON-объект.")
        return data

    def _guard(self, mutating: bool) -> None:
        # Защита от DNS-rebinding: принимаем только наш Host.
        if self.headers.get("Host", "") not in self.allowed_hosts:
            raise ApiError("Недопустимый Host.", HTTPStatus.FORBIDDEN)
        # Защита от CSRF: изменяющие запросы только с нашим заголовком.
        if mutating and self.headers.get(CSRF_HEADER) != "1":
            raise ApiError("Отсутствует заголовок защиты от CSRF.", HTTPStatus.FORBIDDEN)

    def _dispatch(self, method: str) -> None:
        url = urlsplit(self.path)
        parts = [p for p in url.path.split("/") if p]
        query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        try:
            self._guard(mutating=method != "GET")
            if not parts or parts[0] != "api":
                if method != "GET":
                    raise ApiError("Не найдено.", HTTPStatus.NOT_FOUND)
                return self._static(url.path)
            result = self._api(method, parts[1:], query)
            self._json(result)
        except ApiError as exc:
            self._json({"error": str(exc)}, exc.status)
        except (registry.RegistryError, storage.StorageError, cfgmod.ConfigError) as exc:
            self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # noqa: BLE001
            self._json({"error": f"Внутренняя ошибка: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_GET(self):  # noqa: N802
        self._dispatch("GET")

    def do_POST(self):  # noqa: N802
        self._dispatch("POST")

    def do_PUT(self):  # noqa: N802
        self._dispatch("PUT")

    def do_DELETE(self):  # noqa: N802
        self._dispatch("DELETE")

    def _static(self, path: str) -> None:
        name = "index.html" if path in ("", "/") else path.lstrip("/")
        target = (STATIC_DIR / name).resolve()
        if STATIC_DIR.resolve() not in target.parents or not target.is_file():
            raise ApiError("Не найдено.", HTTPStatus.NOT_FOUND)
        ctype = {"html": "text/html", "js": "text/javascript", "css": "text/css"}.get(target.suffix[1:], "text/plain")
        self._send(200, target.read_bytes(), ctype + "; charset=utf-8")

    # --- API routes
    def _api(self, method: str, parts: list[str], query: dict):
        if parts == ["memory"]:  # общая память
            path = registry.global_memory_path()
            if method == "GET":
                registry.ensure_home()
                return {"text": path.read_text(encoding="utf-8")}
            if method == "PUT":
                storage.atomic_write_text(path, str(self._body().get("text", "")))
                return {"ok": True}

        if parts and parts[0] == "jobs" and len(parts) == 2 and method == "GET":
            return JOBS.get(int(parts[1])).to_dict()

        if parts == ["projects"]:
            if method == "GET":
                return [dict(p, tasks=len(storage.list_task_ids(Path(p["path"])))) for p in registry.list_projects()]
            if method == "POST":
                body = self._body()
                return registry.add_project(str(body.get("path", "")), body.get("name") or None)

        if len(parts) >= 2 and parts[0] == "projects":
            project = registry.get_project(parts[1])
            root = Path(project["path"])
            rest = parts[2:]
            if rest == [] and method == "DELETE":
                registry.remove_project(project["id"])
                return {"ok": True}
            if rest == ["memory"]:
                if method == "GET":
                    return {"text": storage.ensure_memory(root).read_text(encoding="utf-8")}
                if method == "PUT":
                    storage.atomic_write_text(storage.memory_path(root), str(self._body().get("text", "")))
                    return {"ok": True}
            if rest == ["config"]:
                if method == "GET":
                    return {"text": cfgmod.config_path(root).read_text(encoding="utf-8")}
                if method == "PUT":
                    text = str(self._body().get("text", ""))
                    try:
                        parsed = json.loads(text)
                        cfgmod.validate_config(cfgmod._merge_defaults(parsed))
                    except json.JSONDecodeError as exc:
                        raise ApiError(f"Некорректный JSON: {exc}") from exc
                    storage.atomic_write_text(cfgmod.config_path(root), text.rstrip() + "\n")
                    return {"ok": True}
            if rest == ["tasks"]:
                if method == "GET":
                    return list_tasks(project)
                if method == "POST":
                    return self._create_task(project, self._body())
            if len(rest) >= 2 and rest[0] == "tasks":
                task_id = storage.validate_task_id(rest[1])
                if rest[2:] == [] and method == "GET":
                    return task_detail(project, task_id)
                if rest[2:] == ["log"] and method == "GET":
                    return {"text": read_log(project, task_id, query.get("name", ""))}
                if rest[2:] == ["actions"] and method == "POST":
                    body = self._body()
                    return JOBS.start(project, task_id, str(body.get("action", "")), body).to_dict()
        raise ApiError("Не найдено.", HTTPStatus.NOT_FOUND)

    def _create_task(self, project: dict, body: dict) -> dict:
        spec = str(body.get("spec", "")).strip()
        if not spec:
            raise ApiError("Описание тикета пустое.")
        root = Path(project["path"])
        task_id = body.get("task_id") or storage.next_task_id(root)
        st = storage.TaskStorage(root, task_id)
        state = st.create()
        st.write_spec(spec)
        st.write_plan(f"# План задачи {task_id}\n\n(план еще не построен)\n")
        state["title"] = (str(body.get("title") or "").strip() or spec.splitlines()[0])[:120]
        st.save_state(state)
        result = {"task_id": task_id}
        if body.get("plan"):
            result["job"] = JOBS.start(project, task_id, "plan", {}).to_dict()
        return result


def make_server(port: int, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    real_port = server.server_address[1]
    Handler.allowed_hosts = {f"127.0.0.1:{real_port}", f"localhost:{real_port}"}
    return server


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Веб-интерфейс task-orchestrator (только localhost).")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="не открывать браузер")
    args = ap.parse_args(argv)
    registry.ensure_home()
    server = make_server(args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"task-orchestrator: {url}  (Ctrl+C — остановить)")
    print(f"Данные: {registry.home()}")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановлено.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
