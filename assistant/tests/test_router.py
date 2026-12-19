import pytest

from core.llm import LLMError, ScriptedLLM
from core.router import Router

DEVICES = ["Свет в спальне", "Увлажнитель"]


def make(mode="hybrid", label="general_complex", cloud=True):
    llm = ScriptedLLM(labels=lambda _text: label)
    return Router(mode, llm, cloud, contacts=["Айгуля Серикова", {"name": "Данияр"}], devices=DEVICES), llm


@pytest.mark.parametrize(
    "text, reason",
    [
        ("Я потратил 5000 тг на такси", "сумма"),
        ("Отложи 20 тысяч", "сумма"),
        ("Кеше 3 мың теңге жұмсадым", "сумма"),
        ("Запиши 5000 на такси", "сумма"),
        ("Сегодня купил молоко за 700", "сумма"),
        ("Такси үшін 5000 жаздым", "сумма"),
        ("Покажи мои траты", "деньги"),
        ("Напомни про приём у стоматолога", "здоровье"),
        ("Когда придёт зарплата?", "деньги"),
        ("Айлығым қашан түседі?", "деньги"),
        ("Сколько я должен по кредиту", "деньги"),
        ("У меня долги", "деньги"),
        ("Қарызымды қайтаруым керек", "деньги"),
        ("Напомни принять лекарство", "здоровье"),
        ("Дәрігерге жазылу керек", "здоровье"),
        ("Дәрі ішуді еске сал", "здоровье"),
        ("Моя карта 4400 1234 5678 9010", "номер карты или счёта"),
        ("Счёт KZ86 125K ZT50 0410 0100", "номер карты или счёта"),
        ("Мой ИИН 900101300123", "ИИН"),
        ("Позвони +7 701 123 45 67", "телефон"),
        ("Напиши на a.b@mail.kz", "электронная почта"),
        ("Я живу на улице Абая", "адрес"),
        ("Абай көшесі 12", "адрес"),
        ("Что подарить Айгуле?", "имя контакта"),
        ("Данияру позвони", "имя контакта"),
        ("Айгуляға сыйлық", "имя контакта"),
        ("Выключи свет в спальне", "устройство"),
        ("Жарықты өшір", "устройство"),
        ("Включи увлажнитель", "устройство"),
        ("Есікті аш", "устройство"),
    ],
)
async def test_personal_stays_local_without_classifier(text, reason):
    router, llm = make()
    d = await router.route(text)
    assert (d.target, d.stage, d.reason) == ("local", "rules", reason)
    assert llm.classify_calls == []


@pytest.mark.parametrize(
    "text",
    [
        "Объясни подробно теорию относительности",
        "Как долго живут черепахи?",
        "Напиши эссе о поэзии Абая",
        "Қазақ хандығының тарихы туралы эссе жаз",
        "Сравни Python 3 и Go",
    ],
)
async def test_general_goes_to_classifier(text):
    router, llm = make()
    d = await router.route(text)
    assert (d.target, d.stage) == ("cloud", "classifier")
    assert len(llm.classify_calls) == 1


@pytest.mark.parametrize("label", ["personal", "home", "general_simple"])
async def test_other_labels_stay_local(label):
    router, _ = make(label=label)
    assert (await router.route("Расскажи что-нибудь")).target == "local"


async def test_forced_modes():
    router, llm = make("force_cloud")
    assert (await router.route("Моя зарплата 500000 тг")).target == "cloud"
    router, llm = make("force_local")
    assert (await router.route("Сравни Python и Go")).target == "local"
    assert llm.classify_calls == []


async def test_without_cloud_everything_is_local():
    for mode in ("hybrid", "force_cloud"):
        router, llm = make(mode, cloud=False)
        assert (await router.route("Сравни Python и Go")).target == "local"
        assert llm.classify_calls == []


async def test_classifier_failure_is_local():
    router, llm = make()

    async def broken(*_args, **_kwargs):
        raise LLMError("нет связи")

    llm.classify = broken
    assert (await router.route("Сравни Python и Go")).target == "local"


def test_classifier_must_be_local():
    with pytest.raises(ValueError):
        Router("hybrid", ScriptedLLM(is_local=False), True)
