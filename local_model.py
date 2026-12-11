"""Управление локальной моделью (mlx_lm.server) из программы.

Всё лежит в папке проекта:
  .venv/   — окружение Python с mlx-lm (создает install.command)
  models/  — скачанные модели (HF_HOME), чтобы не засорять ~/.cache

Настройки — в ~/.task-orchestrator/settings.json:
  {"local_model": {"model": "<id с Hugging Face>", "port": 8080, "autostart": false}}
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import registry
import storage

APP_DIR = Path(__file__).resolve().parent
VENV_DIR = APP_DIR / ".venv"
MODELS_DIR = APP_DIR / "models"
DEFAULTS = {"model": "", "port": 8080, "autostart": False}


class LocalModelError(Exception):
    pass


# ------------------------------------------------------------------ settings


def _settings_path() -> Path:
    return registry.home() / "settings.json"


def _load_all() -> dict:
    try:
        data = json.loads(_settings_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def get_settings() -> dict:
    s = dict(DEFAULTS)
    s.update(_load_all().get("local_model") or {})
    return s


def save_settings(model: str | None = None, port: int | None = None, autostart: bool | None = None) -> dict:
    s = get_settings()
    if model is not None:
        model = model.strip()
        if any(c in model for c in " \t\n\"'`;$&|<>"):
            raise LocalModelError("Некорректный id модели.")
        s["model"] = model
    if port is not None:
        port = int(port)
        if not 1024 <= port <= 65535:
            raise LocalModelError("Порт должен быть от 1024 до 65535.")
        s["port"] = port
    if autostart is not None:
        s["autostart"] = bool(autostart)
    data = _load_all()
    data["local_model"] = s
    registry.home().mkdir(parents=True, exist_ok=True)
    storage.atomic_write_text(_settings_path(), json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    return s


# ------------------------------------------------------------------ server


_CONDA_MARKERS = ("anaconda", "miniconda", "miniforge", "mambaforge", "/condabin")


def clean_env(**extra) -> dict:
    """Окружение без conda: чтобы MLX не подхватывал библиотеки Anaconda (MPICH и т.п.)."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("CONDA_", "_CE_")) and k not in (
               "PYTHONHOME", "PYTHONPATH", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH")}
    env["PATH"] = os.pathsep.join(
        p for p in env.get("PATH", "").split(os.pathsep) if not any(m in p.lower() for m in _CONDA_MARKERS))
    # MLX ищет libmpi.dylib и находит MPICH из Anaconda: он не подходит и только мешает.
    # Несуществующее имя библиотеки = MPI выключен (для одного Mac он и не нужен).
    env["MLX_MPI_LIBNAME"] = "mlx-mpi-disabled.dylib"
    env.update(extra)
    return env


def server_binary() -> str | None:
    """mlx_lm.server: из .venv проекта, иначе из PATH (pipx и т.п.). Переопределение: TASK_ORCH_MLX_BIN."""
    override = os.environ.get("TASK_ORCH_MLX_BIN")
    if override:
        return override
    local = VENV_DIR / "bin" / "mlx_lm.server"
    if local.exists():
        return str(local)
    return shutil.which("mlx_lm.server")


def port_responds(port: int, timeout: float = 1.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:  # noqa: BLE001
        return False


def _log_path() -> Path:
    return registry.home() / "local-model.log"


class LocalModelServer:
    """Один сервер модели, запущенный этой программой (останавливается вместе с ней)."""

    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.model: str | None = None
        self.port: int | None = None
        self.started_at: float | None = None
        self._lock = threading.Lock()

    def managed_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> dict:
        with self._lock:
            s = get_settings()
            if not s["model"]:
                raise LocalModelError("Укажите id модели (например, mlx-community/...-4bit).")
            if self.managed_alive():
                raise LocalModelError("Сервер уже запущен программой. Остановите его, чтобы сменить модель.")
            if port_responds(s["port"]):
                raise LocalModelError(f"Порт {s['port']} уже занят другим сервером: остановите его или смените порт.")
            binary = server_binary()
            if not binary:
                raise LocalModelError("MLX не установлен: запустите install.command в папке программы.")
            MODELS_DIR.mkdir(exist_ok=True)
            env = clean_env(HF_HOME=str(MODELS_DIR))
            log = open(_log_path(), "w", encoding="utf-8")  # noqa: SIM115 — живет вместе с процессом
            log.write(f"$ mlx_lm.server --model {s['model']} --host 127.0.0.1 --port {s['port']}\n")
            log.write(f"(модели хранятся в {MODELS_DIR}; первый запуск скачивает модель — это долго)\n\n")
            log.flush()
            self.proc = subprocess.Popen(
                [binary, "--model", s["model"], "--host", "127.0.0.1", "--port", str(s["port"])],
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                start_new_session=True,
            )
            log.close()  # дескриптор унаследован процессом
            # macOS: не давать Mac заснуть, пока жив сервер (иначе сон обрывает скачивание)
            caffeinate = shutil.which("caffeinate")
            if caffeinate:
                subprocess.Popen([caffeinate, "-i", "-w", str(self.proc.pid)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
            self.model, self.port, self.started_at = s["model"], s["port"], time.time()
            return self.status()

    def stop(self) -> dict:
        with self._lock:
            if self.managed_alive():
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            self.proc = None
            return self.status()

    def _note_exit(self) -> bool:
        """Один раз дописывает в лог код выхода: без него падение «молча» не понять."""
        if self.proc is None or getattr(self.proc, "_exit_noted", False):
            return False
        self.proc._exit_noted = True  # type: ignore[attr-defined]
        rc = self.proc.returncode
        if rc is not None and rc < 0:
            import signal
            try:
                name = signal.Signals(-rc).name
            except ValueError:
                name = str(-rc)
            hint = {
                "SIGKILL": "система убила процесс — чаще всего не хватило памяти (модель слишком большая)",
                "SIGSEGV": "аварийное падение внутри библиотеки",
                "SIGBUS": "аварийное падение внутри библиотеки",
                "SIGABRT": "аварийное завершение внутри библиотеки",
            }.get(name, "процесс остановлен сигналом")
            msg = f"\n[task-orchestrator] сервер завершился: сигнал {name} — {hint}\n"
        else:
            msg = f"\n[task-orchestrator] сервер завершился с кодом {rc}\n"
        try:
            with open(_log_path(), "a", encoding="utf-8") as f:
                f.write(msg)
            return True
        except OSError:
            return False

    def status(self) -> dict:
        s = get_settings()
        try:
            full_log = _log_path().read_text(encoding="utf-8", errors="replace")
        except OSError:
            full_log = ""
        download = download_progress(full_log)
        port = self.port if self.managed_alive() else s["port"]
        alive = self.managed_alive()
        ready = port_responds(port)
        if ready and alive and download is not None and download < 100:
            state = "loading"  # mlx_lm.server отвечает на /v1/models раньше, чем докачает модель
        elif ready:
            state = "ready"
        elif alive:
            state = "loading"  # скачивает или загружает модель в память
        elif self.proc is not None:
            state = "crashed"
            if self._note_exit():
                full_log = _log_path().read_text(encoding="utf-8", errors="replace")
        else:
            state = "stopped"
        log_tail = _ACCESS_RE.sub("", full_log).replace("\n\n\n", "\n")[-4000:]  # без опросов статуса
        return {
            "settings": s,
            "installed": server_binary() is not None,
            "venv": str(VENV_DIR),
            "models_dir": str(MODELS_DIR),
            "state": state,
            "managed": alive,
            "external": ready and not alive,  # отвечает сервер, запущенный не нами
            "running_model": self.model if alive else None,
            "base_url": f"http://localhost:{port}/v1/chat/completions",
            "log": log_tail,
            "download": download if state == "loading" else None,
        }


_FETCH_RE = re.compile(r"Fetching \d+ files:\s*(\d+)%")
_ACCESS_RE = re.compile(r'^.*"GET /v1/models HTTP/1\.[01]" 200 -\s*$', re.M)


def download_progress(log: str) -> int | None:
    """Процент последней строки «Fetching N files: X%» из лога (None — скачивания не было)."""
    found = _FETCH_RE.findall(log)
    return int(found[-1]) if found else None


SERVER = LocalModelServer()
