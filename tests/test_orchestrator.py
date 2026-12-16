"""Unit-тесты task-orchestrator (unittest, моки HTTP и subprocess).

Запуск из корня проекта:  python -m unittest discover -s tests
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as cfgmod  # noqa: E402
import git_utils  # noqa: E402
import llm_client  # noqa: E402
import orchestrator  # noqa: E402
import prompts  # noqa: E402
import storage  # noqa: E402
from llm_client import LLMClient, LLMError, LLMResponse  # noqa: E402

PY = sys.executable.replace("\\", "/")


class FakeHTTPResponse:
    def __init__(self, payload):
        self._data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeOpener:
    """Подменяет urllib opener: отдает заранее заданные ответы/исключения и запоминает запросы."""

    def __init__(self, *results):
        self.results = list(results)
        self.requests = []

    def open(self, req, timeout=None):
        self.requests.append(req)
        item = self.results.pop(0)
        if isinstance(item, BaseException):
            raise item
        return FakeHTTPResponse(item)


def http_error(code):
    return urllib.error.HTTPError("http://x", code, "err", {}, io.BytesIO(b'{"error":"x"}'))


class TempRepoTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="orch-test-")
        self.root = Path(self.tmp).resolve()
        self.home = Path(tempfile.mkdtemp(prefix="orch-home-")).resolve()
        self._env = mock.patch.dict(os.environ, {"TASK_ORCH_HOME": str(self.home)})
        self._env.start()

    def tearDown(self):
        self._env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)
        shutil.rmtree(self.home, ignore_errors=True)

    def cli(self, *argv) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = orchestrator.main(["-C", str(self.root), *argv])
        return code, out.getvalue(), err.getvalue()

    def set_config(self, **updates):
        path = cfgmod.config_path(self.root)
        cfg = json.loads(path.read_text(encoding="utf-8"))
        for key, value in updates.items():
            cfg[key] = value
        path.write_text(json.dumps(cfg), encoding="utf-8")

    def state(self, task="T1"):
        return json.loads((self.root / ".ai-tasks" / task / "state.json").read_text(encoding="utf-8"))


# ===================================================================== init / config


class TestInit(TempRepoTestCase):
    def test_init_creates_default_config(self):
        code, out, _ = self.cli("init")
        self.assertEqual(code, 0)
        cfg = json.loads(cfgmod.config_path(self.root).read_text(encoding="utf-8"))
        self.assertEqual(set(cfg["roles"]), {"planner", "executor", "reviewer"})
        self.assertEqual(cfg["roles"]["executor"]["provider"], "openai_compatible")
        self.assertIn(".env", cfg["context"]["ignore_patterns"])
        self.assertEqual(cfg["timeouts"]["check_seconds"], 120)
        cfgmod.load_config(self.root)  # валиден

    def test_init_refuses_overwrite_without_force(self):
        self.cli("init")
        path = cfgmod.config_path(self.root)
        path.write_text('{"custom": true}', encoding="utf-8")
        code, _, err = self.cli("init")
        self.assertEqual(code, 1)
        self.assertIn("--force", err)
        self.assertEqual(path.read_text(encoding="utf-8"), '{"custom": true}')

    def test_init_force_overwrites(self):
        self.cli("init")
        cfgmod.config_path(self.root).write_text("{}", encoding="utf-8")
        code, _, _ = self.cli("init", "--force")
        self.assertEqual(code, 0)
        self.assertIn("roles", json.loads(cfgmod.config_path(self.root).read_text(encoding="utf-8")))

    def test_invalid_config_reported(self):
        self.cli("init")
        cfgmod.config_path(self.root).write_text("{not json", encoding="utf-8")
        with self.assertRaises(cfgmod.ConfigError):
            cfgmod.load_config(self.root)
        cfgmod.config_path(self.root).write_text(
            json.dumps({"roles": {"planner": {"provider": "foo"}}}), encoding="utf-8")
        with self.assertRaises(cfgmod.ConfigError):
            cfgmod.load_config(self.root)

    def test_help_for_every_command(self):
        for cmd in ("init", "new", "plan", "run", "check", "review", "status"):
            with self.subTest(cmd=cmd), contextlib.redirect_stdout(io.StringIO()) as out:
                with self.assertRaises(SystemExit) as cm:
                    orchestrator.main([cmd, "--help"])
                self.assertEqual(cm.exception.code, 0)
                self.assertIn("usage", out.getvalue())


# ===================================================================== secrets


class TestContextFiltering(TempRepoTestCase):
    def setUp(self):
        super().setUp()
        self.ctx_cfg = cfgmod.default_config()["context"]
        files = {
            "app/main.py": "print('hello')\n",
            ".env": "SECRET=1\n",
            ".env.production": "SECRET=2\n",
            "config/.ENV.local": "SECRET=3\n",
            "certs/server.pem": "-----BEGIN-----\n",
            "id.key": "KEY\n",
            "node_modules/lib/index.js": "x\n",
            ".git/config": "[core]\n",
            "app/__pycache__/main.cpython-311.pyc": "bin\n",
        }
        for rel, text in files.items():
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")

    def test_is_ignored(self):
        pats = self.ctx_cfg["ignore_patterns"]
        for rel in (".env", ".env.local", "a/b/.env", "x.pem", "deep/dir/id.key", "node_modules/a.js",
                    ".git/HEAD", "venv/lib/x.py", "src/__pycache__/m.pyc", ".ENV", "a\\b\\.env"):
            self.assertTrue(storage.is_ignored(rel, pats), rel)
        for rel in ("app/main.py", "envelope.py", "docs/key_points.md", "environment.md"):
            self.assertFalse(storage.is_ignored(rel, pats), rel)

    def test_secrets_never_read_explicit_files(self):
        requested = ["app/main.py", ".env", ".env.production", "config/.ENV.local",
                     "certs/server.pem", "id.key", "node_modules/lib/index.js", ".git/config"]
        real_read_bytes = Path.read_bytes
        opened = []

        def spy(path_self):
            opened.append(path_self.name)
            return real_read_bytes(path_self)

        with mock.patch.object(Path, "read_bytes", spy):
            ctx = storage.collect_context(self.root, requested, self.ctx_cfg)
        self.assertEqual(ctx.included, ["app/main.py"])
        self.assertNotIn("SECRET", ctx.text)
        self.assertNotIn("BEGIN", ctx.text)
        self.assertEqual(opened, ["main.py"])  # секретные файлы даже не открывались
        self.assertEqual(len(ctx.skipped), len(requested) - 1)

    def test_secrets_filtered_on_directory_walk(self):
        ctx = storage.collect_context(self.root, ["."], self.ctx_cfg)
        self.assertEqual(ctx.included, ["app/main.py"])
        self.assertNotIn("SECRET", ctx.text)

    @unittest.skipIf(os.name == "nt", "symlink требует прав на Windows")
    def test_symlink_to_secret_is_blocked(self):
        os.symlink(self.root / ".env", self.root / "app" / "innocent.txt")
        ctx = storage.collect_context(self.root, ["app/innocent.txt"], self.ctx_cfg)
        self.assertEqual(ctx.included, [])
        self.assertNotIn("SECRET", ctx.text)

    def test_outside_root_is_blocked(self):
        outside = Path(tempfile.mkdtemp())
        try:
            (outside / "x.py").write_text("OUTSIDE", encoding="utf-8")
            ctx = storage.collect_context(self.root, [str(outside / "x.py"), "../x.py"], self.ctx_cfg)
            self.assertEqual(ctx.included, [])
            self.assertNotIn("OUTSIDE", ctx.text)
        finally:
            shutil.rmtree(outside)

    def test_truncation(self):
        (self.root / "big.txt").write_text("q" * 500, encoding="utf-8")
        (self.root / "big2.txt").write_text("z" * 500, encoding="utf-8")
        cfg = dict(self.ctx_cfg, max_file_chars=100, max_total_chars=150)
        ctx = storage.collect_context(self.root, ["big.txt", "big2.txt", "app/main.py"], cfg)
        self.assertEqual(ctx.text.count("q"), 100)
        self.assertEqual(ctx.text.count("z"), 50)
        self.assertIn("big.txt", ctx.truncated)
        self.assertIn(("app/main.py", "превышен max_total_chars"), ctx.skipped)


# ===================================================================== path traversal


class TestApplySafety(TempRepoTestCase):
    pats = cfgmod.default_config()["context"]["ignore_patterns"]

    def test_parse_file_blocks(self):
        text = (
            "Вот изменения:\n<<<FILE: app/a.py>>>\nprint(1)\n<<<END_FILE>>>\n"
            "<<<FILE: `app/b.py` >>>\n```python\nprint(2)\n```\n<<<END_FILE>>>\nготово"
        )
        self.assertEqual(storage.parse_file_blocks(text),
                         [("app/a.py", "print(1)\n"), ("app/b.py", "print(2)\n")])

    def test_valid_write(self):
        written = storage.apply_file_blocks(self.root, [("pkg/new/mod.py", "x = 1\n")], self.pats)
        self.assertEqual(written, ["pkg/new/mod.py"])
        self.assertEqual((self.root / "pkg/new/mod.py").read_text(encoding="utf-8"), "x = 1\n")

    def test_traversal_blocked(self):
        outside_name = f"evil_{os.getpid()}.py"
        for bad in (f"../{outside_name}", f"a/../../{outside_name}", "/tmp/" + outside_name,
                    "..", ".", ""):
            with self.subTest(path=bad), self.assertRaises(storage.SecurityError):
                storage.apply_file_blocks(self.root, [(bad, "pwned\n")], self.pats)
        self.assertFalse((self.root.parent / outside_name).exists())

    def test_ignored_targets_blocked(self):
        for bad in (".env", "conf/.env.local", "certs/x.pem", ".git/hooks/pre-commit",
                    ".ai-tasks/T1/state.json"):
            with self.subTest(path=bad), self.assertRaises(storage.SecurityError):
                storage.apply_file_blocks(self.root, [(bad, "x\n")], self.pats)
        self.assertFalse((self.root / ".env").exists())

    def test_all_or_nothing(self):
        with self.assertRaises(storage.SecurityError):
            storage.apply_file_blocks(self.root, [("ok.py", "1\n"), ("../bad.py", "2\n")], self.pats)
        self.assertFalse((self.root / "ok.py").exists())

    @unittest.skipIf(os.name == "nt", "symlink требует прав на Windows")
    def test_symlink_escape_blocked(self):
        outside = Path(tempfile.mkdtemp())
        try:
            os.symlink(outside, self.root / "link")
            with self.assertRaises(storage.SecurityError):
                storage.apply_file_blocks(self.root, [("link/x.py", "1\n")], self.pats)
            self.assertFalse((outside / "x.py").exists())
        finally:
            shutil.rmtree(outside)


# ===================================================================== llm_client


OPENAI_CFG = {
    "provider": "openai_compatible", "base_url": "http://localhost:11434/v1/chat/completions",
    "api_key_env": "", "model": "qwen", "temperature": 0.1, "max_tokens": 100,
}
ANTHROPIC_CFG = {
    "provider": "anthropic", "base_url": "https://api.anthropic.com/v1/messages",
    "api_key_env": "TEST_ANTHROPIC_KEY", "model": "claude-opus-5-5", "temperature": None,
    "max_tokens": 1000,
}


class TestLLMClient(unittest.TestCase):
    def run_client(self, cfg, *results, env=None):
        opener = FakeOpener(*results)
        client = LLMClient("executor", cfg, timeout=5, sleep=mock.Mock())
        with mock.patch.dict(os.environ, env or {}, clear=False), \
                mock.patch.object(LLMClient, "_opener", return_value=opener):
            resp = client.complete("SYS", "USER")
        return resp, opener, client

    def test_openai_parsing_and_request(self):
        payload = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 11, "completion_tokens": 7}}
        resp, opener, _ = self.run_client(OPENAI_CFG, payload)
        self.assertEqual((resp.text, resp.prompt_tokens, resp.completion_tokens), ("hi", 11, 7))
        req = opener.requests[0]
        body = json.loads(req.data)
        self.assertEqual(body["messages"], [{"role": "system", "content": "SYS"},
                                            {"role": "user", "content": "USER"}])
        self.assertEqual((body["model"], body["temperature"], body["max_tokens"]), ("qwen", 0.1, 100))
        self.assertIsNone(req.get_header("Authorization"))

    def test_openai_bearer_and_missing_usage(self):
        cfg = dict(OPENAI_CFG, api_key_env="TEST_OAI_KEY")
        resp, opener, _ = self.run_client(cfg, {"choices": [{"message": {"content": "x"}}]},
                                          env={"TEST_OAI_KEY": "sk-123"})
        self.assertEqual((resp.prompt_tokens, resp.completion_tokens), (0, 0))
        self.assertEqual(opener.requests[0].get_header("Authorization"), "Bearer sk-123")

    def test_anthropic_parsing_and_headers(self):
        payload = {"type": "message", "stop_reason": "end_turn",
                   "content": [{"type": "thinking", "thinking": ""},
                               {"type": "text", "text": "review text"}],
                   "usage": {"input_tokens": 120, "output_tokens": 45}}
        resp, opener, _ = self.run_client(ANTHROPIC_CFG, payload, env={"TEST_ANTHROPIC_KEY": "ak"})
        self.assertEqual((resp.text, resp.prompt_tokens, resp.completion_tokens), ("review text", 120, 45))
        req = opener.requests[0]
        headers = {k.lower(): v for k, v in req.header_items()}
        self.assertEqual(headers["x-api-key"], "ak")
        self.assertEqual(headers["anthropic-version"], "2023-06-01")
        self.assertEqual(headers["content-type"], "application/json")
        body = json.loads(req.data)
        self.assertEqual(body["system"], "SYS")
        self.assertEqual(body["messages"], [{"role": "user", "content": "USER"}])
        self.assertNotIn("temperature", body)  # null в конфиге → поле не отправляется

    def test_openai_strips_thinking(self):
        def parse(text):
            return llm_client.parse_openai_response({"choices": [{"message": {"content": text}}]}).text
        self.assertEqual(parse("<think>хм, подумаю</think>\n<<<FILE: a.py>>>\nx\n<<<END_FILE>>>"),
                         "<<<FILE: a.py>>>\nx\n<<<END_FILE>>>")
        self.assertEqual(parse("рассуждение без открывающего тега</think>Ответ"), "Ответ")
        self.assertEqual(parse("<think>обрезано на середине"), "")
        self.assertEqual(parse("обычный ответ"), "обычный ответ")

    def test_anthropic_simple_content0(self):
        r = llm_client.parse_anthropic_response(
            {"content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 1, "output_tokens": 2}})
        self.assertEqual((r.text, r.prompt_tokens, r.completion_tokens), ("ok", 1, 2))

    def test_anthropic_refusal(self):
        with self.assertRaises(LLMError):
            llm_client.parse_anthropic_response({"stop_reason": "refusal", "content": []})

    def test_missing_api_key_env(self):
        client = LLMClient("reviewer", ANTHROPIC_CFG)
        with mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(LLMError) as cm:
            client.complete("s", "u")
        self.assertIn("TEST_ANTHROPIC_KEY", str(cm.exception))

    def test_invalid_json(self):
        with self.assertRaises(LLMError) as cm:
            self.run_client(OPENAI_CFG, b"<html>not json</html>")
        self.assertIn("JSON", str(cm.exception))

    def test_bad_structure(self):
        with self.assertRaises(LLMError):
            self.run_client(OPENAI_CFG, {"foo": 1})

    def test_retry_on_retryable_status_and_timeout(self):
        ok = {"choices": [{"message": {"content": "ok"}}]}
        opener = FakeOpener(http_error(503), TimeoutError("timed out"), ok)
        sleep = mock.Mock()
        client = LLMClient("executor", OPENAI_CFG, sleep=sleep)
        with mock.patch.object(LLMClient, "_opener", return_value=opener), \
                contextlib.redirect_stderr(io.StringIO()):
            resp = client.complete("s", "u")
        self.assertEqual(resp.text, "ok")
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [2, 5])

    def test_retry_exhausted(self):
        opener = FakeOpener(http_error(429), http_error(500), http_error(502))
        client = LLMClient("executor", OPENAI_CFG, sleep=mock.Mock())
        with mock.patch.object(LLMClient, "_opener", return_value=opener), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(LLMError):
            client.complete("s", "u")
        self.assertEqual(len(opener.requests), 3)

    def test_no_retry_on_400(self):
        opener = FakeOpener(http_error(400))
        sleep = mock.Mock()
        client = LLMClient("executor", OPENAI_CFG, sleep=sleep)
        with mock.patch.object(LLMClient, "_opener", return_value=opener), self.assertRaises(LLMError):
            client.complete("s", "u")
        sleep.assert_not_called()


# ===================================================================== prompts


class TestPromptParsers(unittest.TestCase):
    def test_plan_steps(self):
        text = 'План\n```json\n{"steps": [{"title": "A", "files": ["a.py"]}, {"title": "B", "description": "d"}]}\n```'
        steps = prompts.parse_plan_steps(text)
        self.assertEqual([s["id"] for s in steps], [1, 2])
        self.assertEqual(steps[0]["files"], ["a.py"])
        self.assertTrue(all(s["status"] == "pending" for s in steps))
        with self.assertRaises(prompts.PlanParseError):
            prompts.parse_plan_steps("нет json")

    def test_verdict(self):
        self.assertEqual(prompts.parse_verdict("...\nVERDICT: APPROVED"), "APPROVED")
        self.assertEqual(prompts.parse_verdict("**VERDICT:** CHANGES_REQUESTED"), "CHANGES_REQUESTED")
        self.assertEqual(prompts.parse_verdict("непонятно"), "CHANGES_REQUESTED")


# ===================================================================== workflow / statuses


def fake_complete(*texts, tokens=(10, 5)):
    responses = [LLMResponse(text=t, prompt_tokens=tokens[0], completion_tokens=tokens[1]) for t in texts]
    return mock.patch.object(LLMClient, "complete", side_effect=responses)


class TestWorkflowStatuses(TempRepoTestCase):
    def setUp(self):
        super().setUp()
        self.cli("init")
        self.set_config(checks=[f'"{PY}" -c "print(1)"'])

    def test_new_no_plan(self):
        code, _, _ = self.cli("new", "--task", "T1", "--spec", "Сделать X", "--no-plan")
        self.assertEqual(code, 0)
        st = self.state()
        self.assertEqual((st["status"], st["steps"]), ("created", []))
        self.assertTrue((self.root / ".ai-tasks/T1/logs").is_dir())
        self.assertIn("Сделать X", (self.root / ".ai-tasks/T1/spec.md").read_text(encoding="utf-8"))
        self.assertTrue((self.root / ".ai-tasks/T1/plan.md").exists())

    def test_new_invalid_task_id_and_duplicate(self):
        code, _, err = self.cli("new", "--task", "../x", "--spec", "s", "--no-plan")
        self.assertEqual(code, 1)
        self.assertIn("TASK_ID", err)
        self.cli("new", "--task", "T1", "--spec", "s", "--no-plan")
        code, _, _ = self.cli("new", "--task", "T1", "--spec", "s", "--no-plan")
        self.assertEqual(code, 1)

    def test_new_with_plan(self):
        plan = 'Анализ\n```json\n{"steps": [{"title": "Шаг 1", "files": ["a.py"]}, {"title": "Шаг 2"}]}\n```'
        with fake_complete(plan, tokens=(1000, 500)):
            code, _, _ = self.cli("new", "--task", "T1", "--spec", "Сделать X")
        self.assertEqual(code, 0)
        st = self.state()
        self.assertEqual(st["status"], "planned")
        self.assertEqual([s["title"] for s in st["steps"]], ["Шаг 1", "Шаг 2"])
        self.assertEqual(st["usage"]["planner"]["prompt_tokens"], 1000)
        # 1000 * 4 / 1e6 + 500 * 20 / 1e6
        self.assertAlmostEqual(st["usage"]["planner"]["estimated_cost_usd"], 0.014)
        self.assertTrue((self.root / ".ai-tasks/T1/logs/plan_001.md").exists())
        self.assertIn("Шаг 1", (self.root / ".ai-tasks/T1/plan.md").read_text(encoding="utf-8"))

    def test_plan_command_relogs(self):
        self.cli("new", "--task", "T1", "--spec", "s", "--no-plan")
        plan = '```json\n{"steps": [{"title": "A"}]}\n```'
        with fake_complete(plan, plan):
            self.cli("plan", "--task", "T1")
            self.cli("plan", "--task", "T1")
        self.assertTrue((self.root / ".ai-tasks/T1/logs/plan_002.md").exists())
        self.assertEqual(self.state()["status"], "planned")

    def test_run_apply_check_review_cycle(self):
        plan = '```json\n{"steps": [{"title": "Создать модуль", "files": ["app/mod.py"]}]}\n```'
        with fake_complete(plan):
            self.cli("new", "--task", "T1", "--spec", "s")

        answer = "<<<FILE: app/mod.py>>>\nVALUE = 42\n<<<END_FILE>>>\nГотово."
        with fake_complete(answer, tokens=(300, 100)) as m:
            code, _, _ = self.cli("run", "--task", "T1", "--apply")
        self.assertEqual(code, 0)
        prompt = m.call_args.args[1]
        self.assertIn("Создать модуль", prompt)
        st = self.state()
        self.assertEqual(st["status"], "in_progress")
        self.assertEqual(st["steps"][0]["status"], "done")
        self.assertEqual(st["steps"][0]["attempts"], 1)
        self.assertEqual(st["steps"][0]["log_file"], ".ai-tasks/T1/logs/step_001.md")
        self.assertEqual(st["usage"]["executor"]["prompt_tokens"], 300)
        self.assertEqual((self.root / "app/mod.py").read_text(encoding="utf-8"), "VALUE = 42\n")

        code, _, _ = self.cli("check", "--task", "T1")
        self.assertEqual(code, 0)
        st = self.state()
        self.assertEqual(st["status"], "ready_for_review")
        self.assertEqual(st["checks"][-1]["passed"], True)
        self.assertEqual(st["checks"][-1]["log_file"], ".ai-tasks/T1/logs/check_001.log")

        with mock.patch.object(git_utils, "git_available", return_value=True), \
                mock.patch.object(git_utils, "is_git_repo", return_value=True), \
                mock.patch.object(git_utils, "get_diff", return_value="diff --git a/app/mod.py b/app/mod.py\n+VALUE = 42"), \
                mock.patch.object(git_utils, "get_status", return_value="?? app/mod.py"), \
                fake_complete("## Замечания\n1. [major] нет тестов\nVERDICT: CHANGES_REQUESTED") as m:
            self.cli("review", "--task", "T1")
        self.assertIn("+VALUE = 42", m.call_args.args[1])
        self.assertIn("RESULT: PASSED", m.call_args.args[1])  # лог проверок попал в промпт
        st = self.state()
        self.assertEqual(st["status"], "changes_requested")
        self.assertEqual(st["reviews"][-1]["verdict"], "changes_requested")
        self.assertIn("нет тестов", (self.root / ".ai-tasks/T1/review.md").read_text(encoding="utf-8"))

        # Исправление замечаний: ревью попадает в промпт executor
        with fake_complete("<<<FILE: tests/test_mod.py>>>\nassert True\n<<<END_FILE>>>") as m:
            self.cli("run", "--task", "T1", "--desc", "Добавить тесты", "--apply")
        self.assertIn("нет тестов", m.call_args.args[1])
        self.assertEqual(self.state()["status"], "in_progress")
        self.assertEqual(len(self.state()["steps"]), 2)

        with mock.patch.object(git_utils, "git_available", return_value=True), \
                mock.patch.object(git_utils, "is_git_repo", return_value=True), \
                mock.patch.object(git_utils, "get_diff", return_value="diff"), \
                mock.patch.object(git_utils, "get_status", return_value=""), \
                fake_complete("Всё хорошо.\nVERDICT: APPROVED"):
            self.cli("review", "--task", "T1")
        st = self.state()
        self.assertEqual(st["status"], "done")
        self.assertEqual([r["review_id"] for r in st["reviews"]], [1, 2])

    def test_check_failed(self):
        self.cli("new", "--task", "T1", "--spec", "s", "--no-plan")
        self.set_config(checks=[f'"{PY}" -c "print(1)"', f'"{PY}" -c "import sys; print(\'boom\'); sys.exit(3)"'])
        code, _, _ = self.cli("check", "--task", "T1")
        self.assertEqual(code, 1)
        st = self.state()
        self.assertEqual(st["status"], "checks_failed")
        self.assertFalse(st["checks"][-1]["passed"])
        log = (self.root / ".ai-tasks/T1/logs/check_001.log").read_text(encoding="utf-8")
        self.assertIn("exit code: 3", log)
        self.assertIn("boom", log)

    def test_check_uses_subprocess_with_timeout(self):
        self.cli("new", "--task", "T1", "--spec", "s", "--no-plan")
        self.set_config(checks=["pytest -q"], timeouts={"llm_seconds": 10, "check_seconds": 7})
        fake = subprocess.CompletedProcess("pytest -q", 0, "ok", "")
        with mock.patch("runner.subprocess.run", return_value=fake) as run:
            code, _, _ = self.cli("check", "--task", "T1")
        self.assertEqual(code, 0)
        kwargs = run.call_args.kwargs
        self.assertEqual((run.call_args.args[0], kwargs["shell"], kwargs["timeout"]), ("pytest -q", True, 7))

    def test_check_timeout(self):
        self.cli("new", "--task", "T1", "--spec", "s", "--no-plan")
        with mock.patch("runner.subprocess.run", side_effect=subprocess.TimeoutExpired("x", 1)):
            code, _, _ = self.cli("check", "--task", "T1")
        self.assertEqual(code, 1)
        self.assertEqual(self.state()["status"], "checks_failed")

    def test_run_apply_traversal_marks_step_failed(self):
        self.cli("new", "--task", "T1", "--spec", "s", "--no-plan")
        with fake_complete("<<<FILE: ../escape.py>>>\nx\n<<<END_FILE>>>"):
            code, _, err = self.cli("run", "--task", "T1", "--desc", "do", "--apply")
        self.assertEqual(code, 1)
        self.assertIn("за пределы", err)
        self.assertEqual(self.state()["steps"][0]["status"], "failed")
        self.assertFalse((self.root.parent / "escape.py").exists())

    def test_run_without_apply_writes_nothing(self):
        self.cli("new", "--task", "T1", "--spec", "s", "--no-plan")
        with fake_complete("<<<FILE: a.py>>>\nx\n<<<END_FILE>>>"):
            code, _, _ = self.cli("run", "--task", "T1", "--desc", "do")
        self.assertEqual(code, 0)
        self.assertFalse((self.root / "a.py").exists())
        self.assertEqual(self.state()["steps"][0]["status"], "in_progress")

    def test_run_llm_error_marks_failed(self):
        self.cli("new", "--task", "T1", "--spec", "s", "--no-plan")
        with mock.patch.object(LLMClient, "complete", side_effect=LLMError("down")):
            code, _, err = self.cli("run", "--task", "T1", "--desc", "do")
        self.assertEqual(code, 1)
        self.assertIn("down", err)
        self.assertEqual(self.state()["steps"][0]["status"], "failed")
        self.assertTrue((self.root / ".ai-tasks/T1/logs/step_001.md").exists())

    def test_run_secret_not_sent_to_executor(self):
        (self.root / ".env").write_text("API_KEY=supersecret", encoding="utf-8")
        (self.root / "a.py").write_text("print('a')", encoding="utf-8")
        self.cli("new", "--task", "T1", "--spec", "s", "--no-plan")
        with fake_complete("ok") as m, contextlib.redirect_stderr(io.StringIO()):
            self.cli("run", "--task", "T1", "--desc", "do", "--files", "a.py", ".env")
        self.assertIn("print('a')", m.call_args.args[1])
        self.assertNotIn("supersecret", m.call_args.args[1])

    def test_state_written_atomically(self):
        self.cli("new", "--task", "T1", "--spec", "s", "--no-plan")
        task_dir = self.root / ".ai-tasks/T1"
        with mock.patch("storage.os.replace", wraps=os.replace) as rep:
            storage.TaskStorage(self.root, "T1").save_state(self.state())
        src, dst = rep.call_args.args
        self.assertEqual(Path(src).name, "state.json.tmp")
        self.assertEqual(Path(dst).name, "state.json")
        self.assertFalse((task_dir / "state.json.tmp").exists())

    def test_status_output(self):
        self.cli("new", "--task", "T1", "--spec", "s", "--no-plan")
        self.cli("new", "--task", "T2", "--spec", "s", "--no-plan")
        code, out, _ = self.cli("status")
        self.assertEqual(code, 0)
        self.assertIn("T1", out)
        self.assertIn("T2", out)
        code, out, _ = self.cli("status", "--task", "T1")
        self.assertEqual(code, 0)
        for word in ("planner", "executor", "reviewer", "created"):
            self.assertIn(word, out)


# ===================================================================== real git (если есть)


@unittest.skipUnless(shutil.which("git"), "git не установлен")
class TestGitDiff(TempRepoTestCase):
    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True)

    def test_diff_filters_secrets_and_includes_untracked(self):
        self.git("init", "-q")
        self.git("config", "user.email", "t@example.com")
        self.git("config", "user.name", "t")
        (self.root / "a.py").write_text("a = 1\n", encoding="utf-8")
        (self.root / "conf.pem").write_text("old\n", encoding="utf-8")
        self.git("add", ".")
        self.git("commit", "-qm", "init")
        (self.root / "a.py").write_text("a = 2\n", encoding="utf-8")
        (self.root / "conf.pem").write_text("SECRETPEM\n", encoding="utf-8")
        (self.root / "new.py").write_text("b = 3\n", encoding="utf-8")
        (self.root / ".env").write_text("SECRETENV\n", encoding="utf-8")
        (self.root / ".ai-tasks").mkdir()
        (self.root / ".ai-tasks" / "x.json").write_text("{}", encoding="utf-8")
        pats = cfgmod.default_config()["context"]["ignore_patterns"]
        diff = git_utils.get_diff(self.root, None, pats)
        self.assertIn("+a = 2", diff)
        self.assertIn("+b = 3", diff)
        self.assertNotIn("SECRET", diff)
        self.assertNotIn(".ai-tasks", diff)
        status = git_utils.get_status(self.root, pats)
        self.assertIn("new.py", status)
        self.assertNotIn(".env", status)


# ===================================================================== DoD: e2e против локального сервера


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    reply = "<<<FILE: calc.py>>>\ndef add(a, b):\n    return a + b\n<<<END_FILE>>>\nДобавлена функция add."
    received: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).received.append(body)
        data = json.dumps({
            "choices": [{"message": {"role": "assistant", "content": self.reply}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 20},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class TestEndToEndLocal(TempRepoTestCase):
    """new --no-plan → run --apply (реальный HTTP к локальному мок-серверу) → check → status."""

    def test_full_offline_flow(self):
        server = HTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            self.cli("init")
            cfg = json.loads(cfgmod.config_path(self.root).read_text(encoding="utf-8"))
            cfg["roles"]["executor"]["base_url"] = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
            cfg["checks"] = [f'"{PY}" -c "from calc import add; assert add(2, 3) == 5"']
            cfgmod.config_path(self.root).write_text(json.dumps(cfg), encoding="utf-8")

            self.assertEqual(self.cli("new", "--task", "T1", "--spec", "Функция add", "--no-plan")[0], 0)
            # Прокси из окружения не должен мешать запросу на localhost.
            with mock.patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:9", "http_proxy": "http://127.0.0.1:9"}):
                code, out, err = self.cli("run", "--task", "T1", "--desc", "Создать calc.py", "--apply")
            self.assertEqual(code, 0, err)
            self.assertTrue((self.root / "calc.py").exists())
            self.assertEqual(_MockOpenAIHandler.received[-1]["model"], "qwen2.5-coder:14b")

            code, _, err = self.cli("check", "--task", "T1")
            self.assertEqual(code, 0, err)
            self.assertEqual(self.state()["status"], "ready_for_review")

            code, out, _ = self.cli("status", "--task", "T1")
            self.assertEqual(code, 0)
            self.assertIn("ready_for_review", out)
            self.assertIn("1/1", out)
            self.assertEqual(self.state()["usage"]["executor"]["prompt_tokens"], 50)
        finally:
            server.shutdown()
            server.server_close()


# ===================================================================== memory / options / run --all


class TestMemoryAndExtras(TempRepoTestCase):
    def setUp(self):
        super().setUp()
        self.cli("init")
        self.set_config(checks=[f'"{PY}" -c "print(1)"'])

    def test_memory_in_every_prompt(self):
        storage.memory_path(self.root).write_text("Проект на Django 5", encoding="utf-8")
        import registry
        registry.ensure_home()
        registry.global_memory_path().write_text("Отвечай по-русски", encoding="utf-8")
        self.cli("new", "--task", "T1", "--spec", "s", "--no-plan")
        with fake_complete('```json\n{"steps": [{"title": "A"}]}\n```', "Вариант 1", "ok") as m:
            self.cli("plan", "--task", "T1", "--note", "Берем вариант 2")
            self.cli("options", "--task", "T1")
            self.cli("run", "--task", "T1")
        for call in m.call_args_list:
            self.assertIn("Проект на Django 5", call.args[1])
            self.assertIn("Отвечай по-русски", call.args[1])
        self.assertIn("Берем вариант 2", m.call_args_list[0].args[1])
        self.assertIn("Вариант 1", (self.root / ".ai-tasks/T1/options.md").read_text(encoding="utf-8"))

    def test_auto_task_id_and_title(self):
        self.cli("new", "--spec", "Первая строка\nдетали", "--no-plan")
        self.cli("new", "--spec", "x", "--title", "Своё", "--no-plan")
        self.assertEqual(self.state("TASK-001")["title"], "Первая строка")
        self.assertEqual(self.state("TASK-002")["title"], "Своё")

    def test_run_all(self):
        plan = '```json\n{"steps": [{"title": "A"}, {"title": "B"}]}\n```'
        with fake_complete(plan):
            self.cli("new", "--task", "T1", "--spec", "s")
        with fake_complete("<<<FILE: a.py>>>\na=1\n<<<END_FILE>>>", "<<<FILE: b.py>>>\nb=1\n<<<END_FILE>>>"):
            code, _, _ = self.cli("run", "--task", "T1", "--all")
        self.assertEqual(code, 0)
        st = self.state()
        self.assertEqual([s["status"] for s in st["steps"]], ["done", "done"])
        self.assertEqual(st["status"], "ready_for_review")  # check запущен автоматически

    def test_run_all_stops_on_failure(self):
        plan = '```json\n{"steps": [{"title": "A"}, {"title": "B"}]}\n```'
        with fake_complete(plan):
            self.cli("new", "--task", "T1", "--spec", "s")
        with fake_complete("нет блоков"):
            code, _, _ = self.cli("run", "--task", "T1", "--all")
        self.assertEqual(code, 1)
        self.assertEqual([s["status"] for s in self.state()["steps"]], ["failed", "pending"])


# ===================================================================== web UI API


class WebTestBase(TempRepoTestCase):
    def setUp(self):
        super().setUp()
        import web
        self.web = web
        self.server = web.make_server(0)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        super().tearDown()

    def req(self, method, path, body=None, headers=None):
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        h = {"X-Orchestrator": "1", "Content-Type": "application/json"}
        h.update(headers or {})
        conn.request(method, "/api/" + path, json.dumps(body) if body is not None else None, h)
        r = conn.getresponse()
        data = json.loads(r.read() or b"null")
        conn.close()
        return r.status, data

class TestWebAPI(WebTestBase):
    def test_project_task_flow(self):
        code, p = self.req("POST", "projects", {"path": str(self.root), "name": "Demo App"})
        self.assertEqual(code, 200, p)
        self.assertEqual(p["id"], "demo-app")
        self.assertTrue(cfgmod.config_path(self.root).exists())
        self.assertTrue(storage.memory_path(self.root).exists())
        code, lst = self.req("GET", "projects")
        self.assertEqual(lst[0]["tasks"], 0)

        code, t = self.req("POST", "projects/demo-app/tasks", {"title": "Тикет", "spec": "Сделать X"})
        self.assertEqual((code, t["task_id"]), (200, "TASK-001"))
        code, tasks = self.req("GET", "projects/demo-app/tasks")
        self.assertEqual(tasks[0]["title"], "Тикет")

        self.req("PUT", "projects/demo-app/memory", {"text": "Память X"})
        self.assertEqual(storage.memory_path(self.root).read_text(encoding="utf-8"), "Память X")

        cfg = json.loads(cfgmod.config_path(self.root).read_text(encoding="utf-8"))
        cfg["checks"] = [f'"{PY}" -c "print(42)"']
        code, _ = self.req("PUT", "projects/demo-app/config", {"text": json.dumps(cfg)})
        self.assertEqual(code, 200)
        code, bad = self.req("PUT", "projects/demo-app/config", {"text": "{oops"})
        self.assertEqual(code, 400)

        code, job = self.req("POST", "projects/demo-app/tasks/TASK-001/actions", {"action": "check"})
        self.assertEqual(code, 200, job)
        for _ in range(100):
            _, job = self.req("GET", f"jobs/{job['id']}")
            if not job["running"]:
                break
            time.sleep(0.1)
        self.assertEqual(job["exit_code"], 0, job["output"])
        code, d = self.req("GET", "projects/demo-app/tasks/TASK-001")
        self.assertEqual(d["state"]["status"], "ready_for_review")
        self.assertIn("check_001.log", d["logs"])
        code, log = self.req("GET", "projects/demo-app/tasks/TASK-001/log?name=check_001.log")
        self.assertIn("42", log["text"])

    def test_security_guards(self):
        self.req("POST", "projects", {"path": str(self.root), "name": "p"})
        self.assertEqual(self.req("POST", "projects", {"path": "/"}, {"X-Orchestrator": ""})[0], 403)
        self.assertEqual(self.req("GET", "projects", headers={"Host": "evil.com"})[0], 403)
        self.assertIn(self.req("GET", "projects/p/tasks/../x")[0], (400, 404))
        self.req("POST", "projects/p/tasks", {"spec": "s"})
        self.assertEqual(self.req("GET", "projects/p/tasks/TASK-001/log?name=../state.json")[0], 400)
        self.assertEqual(self.req("POST", "projects/p/tasks/TASK-001/actions", {"action": "rm"})[0], 400)


# ===================================================================== lock / secrets / presets / web extras


class TestFinishing(TempRepoTestCase):
    def test_lock_blocks_concurrent_and_clears_stale(self):
        self.cli("init")
        self.cli("new", "--task", "T1", "--spec", "s", "--no-plan")
        st = storage.TaskStorage(self.root, "T1")
        with storage.TaskLock(st):
            code, _, err = self.cli("check", "--task", "T1")
            self.assertEqual(code, 1)
            self.assertIn("уже выполняется", err)
        self.assertFalse((st.dir / ".lock").exists())
        (st.dir / ".lock").write_text("99999999 old\n", encoding="utf-8")  # процесс давно умер
        self.set_config(checks=[f'"{PY}" -c "print(1)"'])
        code, _, _ = self.cli("check", "--task", "T1")
        self.assertEqual(code, 0)
        self.assertFalse((st.dir / ".lock").exists())

    def test_secrets_store_and_llm_lookup(self):
        import registry
        registry.set_secret("MY_TEST_KEY", "sk-secret")
        path = registry.home() / "secrets.json"
        if os.name != "nt":
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        with mock.patch.dict(os.environ, {"MY_TEST_KEY": ""}):
            self.assertEqual(registry.secret_status("MY_TEST_KEY"), "file")
            client = LLMClient("executor", dict(OPENAI_CFG, api_key_env="MY_TEST_KEY"))
            _, headers, _ = client.build_request("s", "u")
            self.assertEqual(headers["Authorization"], "Bearer sk-secret")
        registry.set_secret("MY_TEST_KEY", "")
        self.assertEqual(registry.secret_status("MY_TEST_KEY"), "missing")
        with self.assertRaises(registry.RegistryError):
            registry.set_secret("bad name;rm", "x")

    def test_presets_are_valid_roles(self):
        for preset in cfgmod.PROVIDER_PRESETS:
            cfg = cfgmod.default_config()
            role = {k: v for k, v in preset.items() if k not in ("id", "label")}
            role["max_tokens"] = 4096
            cfg["roles"]["executor"] = role
            cfgmod.validate_config(cfg)
            self.assertIn(preset["provider"], cfgmod.PROVIDERS)

    def test_ping(self):
        opener = FakeOpener({"model": "qwen", "choices": [{"message": {"content": "ок"}}],
                             "usage": {"prompt_tokens": 5, "completion_tokens": 1}})
        with mock.patch.object(LLMClient, "_opener", return_value=opener):
            detail = LLMClient("executor", OPENAI_CFG).ping()
        self.assertIn("qwen", detail)
        self.assertLessEqual(json.loads(opener.requests[0].data)["max_tokens"], 64)


class TestWebExtras(WebTestBase):
    def wait(self, job):
        for _ in range(200):
            _, job = self.req("GET", f"jobs/{job['id']}")
            if not job["running"]:
                return job
            time.sleep(0.05)
        self.fail("job did not finish")

    def setUp(self):
        super().setUp()
        self.req("POST", "projects", {"path": str(self.root), "name": "p"})
        self.req("POST", "projects/p/tasks", {"spec": "Первая\nвторая", "title": "Старое"})

    def test_edit_archive_and_steps(self):
        code, s = self.req("PUT", "projects/p/tasks/TASK-001", {"title": "Новое", "spec": "Новый текст"})
        self.assertEqual((code, s["title"]), (200, "Новое"))
        self.assertIn("Новый текст", (self.root / ".ai-tasks/TASK-001/spec.md").read_text(encoding="utf-8"))
        self.req("PUT", "projects/p/tasks/TASK-001", {"archived": True})
        self.assertEqual(self.req("GET", "projects/p/tasks")[1], [])
        self.assertEqual(len(self.req("GET", "projects/p/tasks?archived=1")[1]), 1)

        st = storage.TaskStorage(self.root, "TASK-001")
        state = st.load_state()
        state["steps"] = prompts.parse_plan_steps('```json\n{"steps":[{"title":"A"}]}\n```')
        st.save_state(state)
        code, step = self.req("PUT", "projects/p/tasks/TASK-001/steps/1", {"status": "done"})
        self.assertEqual((code, step["status"]), (200, "done"))
        self.assertEqual(self.req("PUT", "projects/p/tasks/TASK-001/steps/1", {"status": "failed"})[0], 400)
        self.assertEqual(self.req("PUT", "projects/p/tasks/TASK-001/steps/9", {"status": "done"})[0], 404)

    def test_keys_and_presets_endpoints(self):
        self.assertTrue(any(p["id"] == "ollama" for p in self.req("GET", "presets")[1]))
        code, st = self.req("PUT", "keys", {"name": "DEEPSEEK_API_KEY", "value": "sk-1"})
        self.assertEqual(st, {"DEEPSEEK_API_KEY": "file"})
        code, st = self.req("GET", "keys?names=DEEPSEEK_API_KEY,NOPE_KEY")
        self.assertEqual(st, {"DEEPSEEK_API_KEY": "file", "NOPE_KEY": "missing"})
        self.assertNotIn("sk-1", json.dumps(st))

    def test_cancel_job(self):
        cfg = json.loads(cfgmod.config_path(self.root).read_text(encoding="utf-8"))
        cfg["checks"] = [f'"{PY}" -c "import time; time.sleep(30)"']
        cfgmod.config_path(self.root).write_text(json.dumps(cfg), encoding="utf-8")
        _, job = self.req("POST", "projects/p/tasks/TASK-001/actions", {"action": "check"})
        time.sleep(0.5)
        self.assertEqual(self.req("PUT", "projects/p/tasks/TASK-001", {"title": "x"})[0], 409)
        self.req("POST", f"jobs/{job['id']}/cancel")
        job = self.wait(job)
        self.assertTrue(job["cancelled"])
        self.assertNotEqual(job["exit_code"], 0)
        time.sleep(0.2)
        self.assertFalse((self.root / ".ai-tasks/TASK-001/.lock").exists())

    def test_health(self):
        with mock.patch.object(LLMClient, "ping", return_value="отвечает"):
            code, res = self.req("POST", "projects/p/health")
        self.assertEqual(code, 200)
        self.assertEqual(set(res), {"planner", "executor", "reviewer"})
        self.assertTrue(all(r["ok"] for r in res.values()))


# ===================================================================== Claude Code (подписка)

FAKE_CLAUDE = r"""
import sys, json, os
args = sys.argv[1:]
prompt = sys.stdin.read()
log = os.environ.get("FAKE_CLAUDE_LOG")
if log:
    with open(log, "w") as f:
        json.dump({"args": args, "stdin": prompt, "cwd": os.getcwd(),
                   "has_key": "ANTHROPIC_API_KEY" in os.environ}, f)
if os.environ.get("FAKE_CLAUDE_MODE") == "error":
    print(json.dumps({"type": "result", "subtype": "success", "is_error": True, "result": "Invalid API key · Please run /login"}))
    sys.exit(1)
if os.environ.get("FAKE_CLAUDE_MODE") == "crash":
    sys.stderr.write("Not logged in")
    sys.exit(2)
print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "ответ: " + prompt,
                  "usage": {"input_tokens": 7, "cache_read_input_tokens": 3, "output_tokens": 4},
                  "modelUsage": {"claude-opus-5-5": {}}}))
"""


@unittest.skipIf(os.name == "nt", "фейковый claude — shell-скрипт")
class TestClaudeCodeProvider(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        script = self.tmp / "fake_claude.py"
        script.write_text(FAKE_CLAUDE, encoding="utf-8")
        self.bin = self.tmp / "claude"
        self.bin.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        self.bin.chmod(0o755)
        self.log = self.tmp / "call.json"
        patcher = mock.patch.dict(os.environ, {"FAKE_CLAUDE_LOG": str(self.log), "ANTHROPIC_API_KEY": "sk-test"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.cfg = {"provider": "claude_code", "base_url": str(self.bin), "model": "opus",
                    "max_tokens": 16000, "temperature": None}

    def test_complete_uses_subscription_cli(self):
        res = LLMClient("planner", self.cfg, timeout=30).complete("SYS", "привет")
        self.assertEqual(res.text, "ответ: привет")
        self.assertEqual((res.prompt_tokens, res.completion_tokens), (10, 4))
        call = json.loads(self.log.read_text())
        self.assertEqual(call["stdin"], "привет")
        args = call["args"]
        self.assertIn("-p", args)
        self.assertEqual(args[args.index("--model") + 1], "opus")
        self.assertEqual(args[args.index("--tools") + 1], "")
        self.assertEqual(args[args.index("--system-prompt") + 1], "SYS")
        self.assertFalse(call["has_key"])  # иначе списание пойдет с API, а не с подписки
        self.assertIn("orch-claude-", call["cwd"])

    def test_errors(self):
        with mock.patch.dict(os.environ, {"FAKE_CLAUDE_MODE": "error"}):
            with self.assertRaises(LLMError) as cm:
                LLMClient("planner", self.cfg).complete("s", "u")
        self.assertIn("/login", str(cm.exception))
        with mock.patch.dict(os.environ, {"FAKE_CLAUDE_MODE": "crash"}):
            with self.assertRaises(LLMError) as cm:
                LLMClient("planner", self.cfg).complete("s", "u")
        self.assertIn("Not logged in", str(cm.exception))
        cfg = dict(self.cfg, base_url=str(self.tmp / "nope" / "claude"))
        with self.assertRaises(LLMError) as cm:
            LLMClient("planner", cfg).complete("s", "u")
        self.assertIn("не найден Claude Code", str(cm.exception))

    def test_ping_and_config(self):
        self.assertIn("по подписке (claude-opus-5-5", LLMClient("reviewer", self.cfg).ping())
        cfg = cfgmod.default_config()
        preset = next(p for p in cfgmod.PROVIDER_PRESETS if p["id"] == "claude-code-opus")
        cfg["roles"]["planner"].update({k: v for k, v in preset.items() if k not in ("id", "label")})
        cfgmod.validate_config(cfg)
        with mock.patch.object(llm_client.shutil, "which", return_value=str(self.bin)):
            self.assertEqual(llm_client.find_claude_binary("claude"), str(self.bin))


# ===================================================================== local model (MLX) manager

FAKE_MLX_SERVER = r"""
import sys, json
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
print("fake mlx server", sys.argv[1:], flush=True)
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        d = json.dumps({"data": []}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


@unittest.skipIf(os.name == "nt", "менеджер MLX рассчитан на macOS")
class TestLocalModel(WebTestBase):
    def setUp(self):
        super().setUp()
        import local_model
        self.lm = local_model
        script = self.home / "fake_mlx.py"
        script.write_text(FAKE_MLX_SERVER, encoding="utf-8")
        launcher = self.home / "mlx_lm.server"
        launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        launcher.chmod(0o755)
        self._bin = mock.patch.dict(os.environ, {"TASK_ORCH_MLX_BIN": str(launcher)})
        self._bin.start()
        self._models = mock.patch.object(local_model, "MODELS_DIR", self.home / "models")
        self._models.start()
        import socket
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.free_port = sock.getsockname()[1]

    def tearDown(self):
        self.lm.SERVER.stop()
        self._bin.stop()
        self._models.stop()
        super().tearDown()

    def test_settings_validation(self):
        with self.assertRaises(self.lm.LocalModelError):
            self.lm.save_settings(model="x; rm -rf /")
        with self.assertRaises(self.lm.LocalModelError):
            self.lm.save_settings(port=80)
        s = self.lm.save_settings(model="mlx-community/Test-4bit", port=self.free_port, autostart=True)
        self.assertEqual(self.lm.get_settings(), s)

    def test_start_status_stop_via_api(self):
        code, st = self.req("POST", "local-model/start")
        self.assertEqual(code, 400)  # модель не указана
        code, st = self.req("PUT", "local-model", {"model": "mlx-community/Test-4bit", "port": self.free_port})
        self.assertEqual((code, st["state"], st["installed"]), (200, "stopped", True))
        code, st = self.req("POST", "local-model/start")
        self.assertEqual(code, 200, st)
        for _ in range(100):
            _, st = self.req("GET", "local-model")
            if st["state"] == "ready":
                break
            time.sleep(0.05)
        self.assertEqual(st["state"], "ready")
        self.assertEqual(st["running_model"], "mlx-community/Test-4bit")
        self.assertIn("--model mlx-community/Test-4bit", st["log"])
        self.assertTrue(st["base_url"].endswith(f":{self.free_port}/v1/chat/completions"))
        self.assertEqual(self.req("POST", "local-model/start")[0], 400)  # уже запущен
        code, st = self.req("POST", "local-model/stop")
        self.assertEqual(st["state"], "stopped")

    def test_clean_env_removes_conda(self):
        with mock.patch.dict(os.environ, {"PATH": "/opt/anaconda3/bin:/opt/homebrew/bin:/usr/bin",
                                          "CONDA_PREFIX": "/opt/anaconda3", "DYLD_LIBRARY_PATH": "/opt/anaconda3/lib"}):
            env = self.lm.clean_env(HF_HOME="/x")
        self.assertEqual(env["PATH"], "/opt/homebrew/bin:/usr/bin")
        self.assertNotIn("CONDA_PREFIX", env)
        self.assertNotIn("DYLD_LIBRARY_PATH", env)
        self.assertEqual(env["HF_HOME"], "/x")
        self.assertEqual(env["MLX_MPI_LIBNAME"], "mlx-mpi-disabled.dylib")  # MPICH из Anaconda не грузится

    def test_download_progress_keeps_loading(self):
        self.assertIsNone(self.lm.download_progress("nothing"))
        log = "Fetching 13 files:  31%|x| 4/13\rFetching 13 files:  77%|x| 10/13\n"
        self.assertEqual(self.lm.download_progress(log), 77)
        self.lm.save_settings(model="mlx-community/Test-4bit", port=self.free_port)
        self.lm.SERVER.start()
        for _ in range(100):
            if self.lm.port_responds(self.free_port):
                break
            time.sleep(0.1)
        with open(self.lm._log_path(), "a", encoding="utf-8") as f:
            f.write(log + '127.0.0.1 - - [x] "GET /v1/models HTTP/1.1" 200 -\n')
        st = self.lm.SERVER.status()
        self.assertEqual(st["state"], "loading")  # сервер отвечает, но модель ещё качается
        self.assertEqual(st["download"], 77)
        self.assertNotIn("GET /v1/models", st["log"])
        with open(self.lm._log_path(), "a", encoding="utf-8") as f:
            f.write("Fetching 13 files: 100%|x| 13/13\n")
        self.assertEqual(self.lm.SERVER.status()["state"], "ready")

    def test_crash_reason_in_log(self):
        launcher = self.home / "crash.sh"
        launcher.write_text("#!/bin/sh\necho starting\nkill -9 $$\n", encoding="utf-8")
        launcher.chmod(0o755)
        with mock.patch.dict(os.environ, {"TASK_ORCH_MLX_BIN": str(launcher)}):
            self.lm.save_settings(model="m/x", port=self.free_port)
            self.lm.SERVER.start()
            self.lm.SERVER.proc.wait(timeout=10)
            st = self.lm.SERVER.status()
            self.lm.SERVER.status()  # второй раз не дублирует
        self.assertEqual(st["state"], "crashed")
        self.assertIn("SIGKILL", st["log"])
        self.assertEqual(self.lm._log_path().read_text().count("SIGKILL"), 1)

    def test_not_installed(self):
        with mock.patch.dict(os.environ, {"TASK_ORCH_MLX_BIN": ""}), \
                mock.patch.object(self.lm, "VENV_DIR", self.home / "nope"), \
                mock.patch.object(self.lm.shutil, "which", return_value=None):
            self.lm.save_settings(model="m/x", port=self.free_port)
            with self.assertRaises(self.lm.LocalModelError) as cm:
                self.lm.SERVER.start()
        self.assertIn("install.command", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
