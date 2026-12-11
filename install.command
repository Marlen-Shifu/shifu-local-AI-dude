#!/bin/bash
# Установка локальной модели (MLX) в папку программы: двойной клик в Finder.
# Создает .venv/ рядом с программой и ставит туда mlx-lm. Модели потом будут в models/.
cd "$(dirname "$0")" || exit 1
pause() { read -n 1 -s -r -p "Нажмите любую клавишу, чтобы закрыть окно…"; echo; }

# Убираем Anaconda/conda из окружения: MLX ставится и работает на Python из Homebrew,
# а библиотеки conda (MPICH и т.п.) могут подмешиваться и мешать.
PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -v -i -E 'anaconda|miniconda|miniforge|mambaforge|/condabin' | paste -sd: -)"
export PATH
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_EXE CONDA_PYTHON_EXE CONDA_PROMPT_MODIFIER _CE_CONDA _CE_M
unset PYTHONHOME PYTHONPATH DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH

if [ "$(uname -m)" != "arm64" ]; then
  echo "MLX работает только на Apple Silicon (M1–M4) в нативном терминале (не через Rosetta)."
  pause; exit 1
fi

PY=""
for c in /opt/homebrew/bin/python3.14 /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 python3.14 python3.13 python3.12 python3.11 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys, platform; sys.exit(0 if sys.version_info >= (3, 11) and platform.machine() == "arm64" else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Нужен Python 3.11+ для arm64. Установите: brew install python@3.14"
  pause; exit 1
fi
echo "Python: $("$PY" --version) ($(command -v "$PY"))"

if [ ! -x .venv/bin/python ]; then
  echo "Создаю окружение .venv …"
  "$PY" -m venv .venv || { echo "Не удалось создать .venv"; pause; exit 1; }
fi

echo "Ставлю mlx-lm (несколько минут) …"
.venv/bin/python -m pip install --upgrade pip >/dev/null
if ! .venv/bin/python -m pip install -r requirements-mlx.txt; then
  echo
  echo "Установка не удалась. Если ошибка про версию Python, попробуйте 3.12:"
  echo "  rm -rf .venv && brew install python@3.12 && python3.12 -m venv .venv  — и запустите install.command снова"
  pause; exit 1
fi

if .venv/bin/python -c "import mlx.core as mx; print('MLX устройство:', mx.default_device())"; then
  echo
  echo "Готово. Дальше: запустите «Task Orchestrator.command» → слева «Локальная модель»"
  echo "→ впишите id модели → «Запустить». Первый запуск скачает модель в папку models/."
else
  echo "mlx-lm установлен, но MLX не запускается — пришлите текст ошибки выше."
fi
pause
