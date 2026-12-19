"""Маршрутизатор запросов: правила (русский и казахский), затем классификатор на локальной модели.

В облако уходит только general_complex. При любом сомнении или сбое — local: персональные данные
не должны покидать компьютер.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from core.llm import LLMClient, LLMError

log = logging.getLogger(__name__)

LOCAL, CLOUD = "local", "cloud"
LABELS = ("personal", "home", "general_simple", "general_complex")  # первая — самая безопасная
HINTS = """personal: the user's own life, money, health, family, plans, documents, contacts, reminders, calendar
home: smart home devices, lights, temperature, locks
general_simple: small talk, simple facts, shopping list, short everyday requests
general_complex: hard general-knowledge tasks with no personal details (long texts, analysis, code, planning)"""


@dataclass(frozen=True)
class RouteDecision:
    target: str  # local | cloud
    reason: str
    stage: str  # rules | classifier | forced (режимы force_local / force_cloud)

    def __str__(self) -> str:
        return f"{self.target} ({self.stage}: {self.reason})"


# ---------------------------------------------------------------- правила

_F = re.I | re.U
RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("номер карты или счёта", re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)|\bKZ\d{2}(?: ?[0-9A-Z]){16}\b", _F)),
    ("ИИН", re.compile(r"(?<!\d)\d{12}(?!\d)|\b(?:иин|жсн)\b", _F)),
    ("телефон", re.compile(r"(?<!\d)(?:\+7|8)[ (-]*\d{3}[ )-]*\d{3}[ -]?\d{2}[ -]?\d{2}(?!\d)", _F)),
    ("электронная почта", re.compile(r"[\w.+-]+@[\w-]+\.\w+", _F)),
    ("пароль", re.compile(r"\b(?:парол|пин-?код|құпия\s?сөз)", _F)),
    (
        "сумма",
        re.compile(
            r"\d\s?(?:(?:тыс\w*|млн|мың|миллион\w*)\.?\s?)?(?:тг\b|тенге|теңге|₸|kzt\b|руб|₽|доллар|\$|€|евро)"
            r"|[$€₸₽]\s?\d|\d\s?(?:мың|тыс\b|тысяч)"
            r"|\bза \d{3,}|\d{3,} (?:на|за|үшін)\b|үшін \d{3,}",  # сумма без валюты: «5000 на такси»
            _F,
        ),
    ),
    (
        "деньги",
        re.compile(
            r"\bзарплат|\bзарабат|\bаванс|\bкредит|\bипотек|\bдолг(?:а|у|и|ом|ов|ам|ами|ах|е)?\b|\bзадолж|\bзайм|\bзаём"
            r"|\bпенси|\b(?:по)?трат|\bрасход|\bбюджет|\bналог"
            r"|\bжалақы|\bайлығ|\bайлық|\bнесие|\bқарыз|\bзейнетақы|\bжұмсад|\bшығын|\bақша|\bсалық",
            _F,
        ),
    ),
    (
        "здоровье",
        re.compile(
            r"\bдиагно|\bболезн|\bболит|\bболею|\bзаболе|\bврач|\bбольниц|\bполиклин|\bлекарств|\bтаблет|\bрецепт\w* от врача"
            r"|\bдавлени|\bинсулин|\bантибиотик|\bпарацетамол|\bибупрофен|\bаспирин|\bанализ\w* (?:крови|мочи)|\bбеременн"
            r"|\bстоматолог|\bтерапевт|\bпедиатр|\bгинеколог|\bхирург|\bневролог|\bпсихолог|\bпсихотерап|\bпсихиатр"
            r"|\bлеч(?:ить|ен|ащ|ус)|\bкашел|\bкашля|\bдиабет|\bдәрі|\bауру|\bауыр(?:ады|ып)|\bқысымым|\bемхана|\bемделу|\bжүкті",
            _F,
        ),
    ),
    (
        "адрес",
        re.compile(
            r"\bул\.|\bулиц|\bпроспект|\bпр-т|\bмкр\b|\bмикрорайон|\bадрес|\bкв\.\s?\d|\bквартир\w* \d|\bдом \d"
            r"|\bкөше(?:сі|де)|\bдаңғыл|\bшағын ?аудан|\bмекен-?жай|\b\d+[- ]?(?:ші|шы)? (?:үй|пәтер)",
            _F,
        ),
    ),
)

# Общие слова об устройствах: работают, даже если Home Assistant недоступен.
DEVICE_WORDS = re.compile(
    r"\bсвет(?:а|у|ом)?\b|\bламп|\bлюстр|\bрозетк|\bкондиционер|\bотоплен|\bтермостат|\bштор|\bжалюзи|\bзамок\b|\bзамк"
    r"|\bсигнализаци|\bворот(?:а|ам)?\b|\bтелевизор|\bчайник|\bумн\w+ дом"
    r"|\bжарық|\bшам(?:ды|дар)|\bшамын|\bперде|\bқұлып|\bқақпа|\bдабыл|\bтеледидар|\bшәйнек|\bесік(?:ті|тің)",
    _F,
)

_WORD = re.compile(r"\w+", re.U)
_VOWELS = "аеёиоуыэюяьйәіөүұ"


def _stem(word: str) -> str:
    """Грубая основа: без конечных гласных, чтобы ловить падежи («Айгуля» -> «Айгулей», «Асель» -> «Аселю»)."""
    word = word.casefold()
    return word.rstrip(_VOWELS) if len(word.rstrip(_VOWELS)) >= 3 else word


def _mentions(text: str, name: str, max_suffix: int = 5) -> bool:
    """Все значимые слова названия встречаются в тексте (с учётом окончаний)."""
    stems = [_stem(w) for w in _WORD.findall(name) if len(w) > 2]
    words = [w.casefold() for w in _WORD.findall(text)]
    return bool(stems) and all(any(w.startswith(s) and len(w) <= len(s) + max_suffix for w in words) for s in stems)


def _contact_names(contacts: Iterable[Any]) -> list[str]:
    return [str(c.get("name", "")) if isinstance(c, dict) else str(c) for c in contacts or []]


class Router:
    def __init__(
        self,
        mode: str,
        classifier: LLMClient,
        cloud_enabled: bool,
        contacts: Sequence[Any] = (),
        devices: Sequence[str] = (),
    ):
        self.mode = mode
        self.classifier = classifier
        self.cloud_enabled = cloud_enabled
        self.contacts = _contact_names(contacts)
        self.devices = list(devices)
        if not classifier.is_local:
            raise ValueError("Классификатор должен работать на локальной модели")

    def match_rules(self, text: str) -> str | None:
        """Причина оставить запрос локально или None."""
        for reason, pattern in RULES:
            if pattern.search(text):
                return reason
        for name in self.contacts:
            # контакт узнаём по любому слову имени: «Асель Нурланова» -> «Асель»
            if any(_mentions(text, part, max_suffix=4) for part in name.split()):
                return "имя контакта"
        if DEVICE_WORDS.search(text) or any(_mentions(text, d) for d in self.devices):
            return "устройство"
        return None

    async def route(self, text: str) -> RouteDecision:
        if self.mode == "force_local":
            return RouteDecision(LOCAL, "режим force_local", "forced")
        if self.mode == "force_cloud":
            if self.cloud_enabled:
                return RouteDecision(CLOUD, "режим force_cloud", "forced")
            return RouteDecision(LOCAL, "облако не настроено", "forced")
        reason = self.match_rules(text)
        if reason:
            return RouteDecision(LOCAL, reason, "rules")
        if not self.cloud_enabled:
            return RouteDecision(LOCAL, "облако не настроено", "rules")
        try:
            label = await self.classifier.classify(text, LABELS, hints=HINTS, default=LABELS[0])
        except LLMError as e:
            log.warning("Классификатор недоступен: %s", e)
            return RouteDecision(LOCAL, "классификатор недоступен", "classifier")
        return RouteDecision(CLOUD if label == "general_complex" else LOCAL, label, "classifier")
