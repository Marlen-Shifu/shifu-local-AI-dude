#!/bin/bash
# Запуск task-orchestrator двойным кликом в Finder (macOS).
# Первый раз macOS может спросить разрешение: ПКМ по файлу → «Открыть».
cd "$(dirname "$0")" || exit 1

# Подхватываем ключи/переменные из профиля shell (если заданы там).
[ -f "$HOME/.zprofile" ] && source "$HOME/.zprofile" >/dev/null 2>&1
[ -f "$HOME/.zshrc" ] && source "$HOME/.zshrc" >/dev/null 2>&1

PY=""
for c in python3.14 python3.13 python3.12 python3.11 /opt/homebrew/bin/python3 /usr/local/bin/python3 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done

if [ -z "$PY" ]; then
  echo "Нужен Python 3.11 или новее (встроенный в macOS python3 — 3.9)."
  echo "Установите:  brew install python@3.12"
  echo "или скачайте с https://www.python.org/downloads/macos/"
  read -n 1 -s -r -p "Нажмите любую клавишу для выхода…"
  exit 1
fi

echo "Python: $("$PY" --version)"
exec "$PY" web.py "$@"
