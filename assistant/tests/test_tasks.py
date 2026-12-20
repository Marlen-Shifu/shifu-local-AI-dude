"""Целостность experiment/tasks.json: состав, разметка, даты, устройства."""
import json
import re
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from config import BASE_DIR
from services.reminders_srv import next_run

DATA = json.loads((BASE_DIR / "experiment/tasks.json").read_text(encoding="utf-8"))
TASKS = DATA["tasks"]
NOW = datetime.fromisoformat(DATA["now"])
TZ = ZoneInfo("Asia/Almaty")
DEVICES = {e["entity_id"] for e in json.loads((BASE_DIR / "services/mock_home.json").read_text(encoding="utf-8"))}
STATE_KEY = {"calendar": "events", "reminders": "reminders", "shopping": "shopping", "expenses": "expenses", "home": "home"}
EXPECTED_KEYS = {
    "shopping_contains_any_of", "shopping_only_any_of", "shopping_bought_any_of", "shopping_exactly_one_of", "shopping_not_contains",
    "shopping_count", "events", "events_count", "reminders", "reminders_count", "expenses", "expenses_count",
    "home", "home_may_change", "confirmation", "tool_result",
}  # fmt: skip


def test_composition():
    assert len({t["id"] for t in TASKS}) == 50
    assert Counter(t["category"] for t in TASKS) == dict.fromkeys(STATE_KEY, 10)
    assert 15 <= sum(t["has_personal_data"] for t in TASKS) <= 18  # примерно треть
    assert len({q for t in TASKS for q in t["query"].values()}) == 100


@pytest.mark.parametrize("t", TASKS, ids=lambda t: t["id"])
def test_task(t):
    assert set(t) == {"id", "category", "difficulty", "has_personal_data", "expected_route", "initial_state", "query", "expected"}
    assert t["difficulty"] in ("simple", "multi_step") and t["expected_route"] in ("local", "cloud")
    if t["has_personal_data"] or t["category"] == "home":
        assert t["expected_route"] == "local"
    assert set(t["query"]) == {"ru", "kk"}
    assert re.search("[әғқңөұүһі]", t["query"]["kk"], re.I) and not re.search("[әғқңөұүһі]", t["query"]["ru"], re.I)
    numbers = [sorted(re.findall(r"\d+", q)) for q in t["query"].values()]
    assert numbers[0] == numbers[1]
    assert set(t["initial_state"]) == {STATE_KEY[t["category"]]}
    for e in t["initial_state"].get("events", []):
        assert e["start"] < e["end"]
    exp = t["expected"]
    assert exp and set(exp) <= EXPECTED_KEYS
    if t["category"] == "home":
        assert set(exp["home"]) | set(exp.get("home_may_change", [])) | set(t["initial_state"]["home"]) <= DEVICES
    for item in [*exp.get("events", []), *t["initial_state"].get("events", [])]:
        for value in (item["start"], item.get("end")):
            for moment in [value] if isinstance(value, str) else value or []:
                assert datetime.fromisoformat(moment).replace(tzinfo=TZ) > NOW
    for r in exp.get("reminders", []):
        for value in r["fires"]:
            for moment in [value] if isinstance(value, str) else value:
                assert datetime.fromisoformat(moment).replace(tzinfo=TZ) > NOW


@pytest.mark.parametrize(
    "task_id, index, cron",
    [("rem-02", 0, "0 9 L-3 * *"), ("rem-03", 0, "0 8 * * *"), ("rem-04", 0, "30 18 * * 1"),
     ("rem-10", 0, "0 11 * * 1-5"), ("rem-10", 1, "0 14 * * 1-5"), ("rem-10", 2, "0 17 * * 1-5")],
)  # fmt: skip
def test_periodic_dates_match_real_schedule(task_id, index, cron):
    """Эталонные даты сверяются с настоящим расчётом расписания."""
    task = next(t for t in TASKS if t["id"] == task_id)
    at = NOW
    for value in task["expected"]["reminders"][index]["fires"]:
        low, high = (value, value) if isinstance(value, str) else value
        at = next_run(cron, at, TZ)
        assert low <= at.strftime("%Y-%m-%dT%H:%M") <= high
