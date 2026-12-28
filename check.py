"""Проверки. python3 check.py — правила и фильтр ответов ИИ, без сети и ключей.
python3 check.py --ai 10 — ещё и прогнать нейросеть 10 раз: советы и отвергнутый вариант,
где она считает сигналы сама (нужен LLM_KEY)."""
import json
import os
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import digest

products, sales, date = digest.load(digest.ROOT / "data/sales.csv", digest.ROOT / "data/products.csv")
cards = {c["sku"]: c for c in digest.find_signals(products, sales)}

# Ожидаемый ответ: эти проблемы заложены в тестовые данные
EXPECTED = {"MAT-06": ["out"], "PLAID-05": ["stock"], "PAN-07": ["drop"], "CURTAIN-08": ["drop"],
            "KNIFE-02": ["ads"], "MUG-12": ["ads"]}


def test_rules():
    assert {s: c["signals"] for s, c in cards.items()} == EXPECTED
    assert cards["PLAID-05"]["facts"]["хватит на дней"] == 12  # 330 / ((25+27+28)/3)
    assert cards["PAN-07"]["facts"]["падение, %"] == 40        # 19 против 31,5
    assert cards["CURTAIN-08"]["facts"]["остаток"] == 700
    assert any(line.startswith("Контекст:") for line in digest.problem_lines(cards["CURTAIN-08"]))
    assert cards["KNIFE-02"]["facts"]["реклама от выручки, %"] == 12  # 4990 / 41400
    # Ловушки: мелкий разброс, дорогая реклама при высокой марже, малый остаток при быстрой поставке
    assert not {"HOOK-11", "CANDLE-04", "BOX-09"} & set(cards)


def test_filter():
    pan, plaid = cards["PAN-07"], cards["PLAID-05"]
    assert digest.check(pan, "Похоже, дело в цене: была 1 900 ₽, стала 2 190 ₽. Верните прежнюю.") is None
    assert digest.check(pan, "Верните цену 1 990 ₽.")              # числа нет в данных
    assert digest.check(plaid, "Закажите поставку и увеличьте рекламу.")
    assert digest.check(plaid, "Закажите поставку и усильте продвижение.")
    assert digest.check(plaid, "Увеличьте расходы на рекламу.")
    assert digest.check(plaid, "Не останавливайте рекламу.")
    assert digest.check(plaid, "Увеличьте заказ и остановите рекламу.") is None
    assert digest.check(plaid, "Закажите поставку, не увеличивайте рекламу.") is None
    assert digest.check(cards["MUG-12"], "Снизьте рекламу кружки 350 мл до 11% выручки.") is None  # 350 — из названия
    assert digest.check(pan, None) and digest.check(pan, "")


def test_week_cost():
    # Сковорода: себестоимость 1900 × 68 % = 1292 ₽. Было 59 850 − 31,5 × 1292 − 5550 = 13 602 ₽ в день,
    # стало 41 610 − 19 × 1292 − 5400 = 11 662 ₽. Разница за неделю — 13 580 ₽
    assert cards["PAN-07"]["week_cost"] == 13600
    # Шторы: в потерю входит и лишняя реклама, 22 898 − 7692 = 15 206 ₽ в день
    assert cards["CURTAIN-08"]["week_cost"] == 106400


def test_bad_days():
    lamp = {"LAMP-01": sales["LAMP-01"]}
    assert "в норме" in digest.render(digest.find_signals(products, lamp), lamp, date)  # спокойный день

    many = [dict(c, advice="я" * 250, by="ИИ") for c in list(cards.values()) * 50]  # большой каталог влезает в Telegram
    assert len(digest.render(many, sales, date)) < 4096

    real, key = digest.ask_llm, os.environ.get("LLM_KEY")
    os.environ["LLM_KEY"] = "test"
    try:
        for bad in ("не JSON", ["список"], {"PAN-07": 5}, {}):  # ИИ ответил мусором — идут типовые советы
            digest.ask_llm = lambda _, bad=bad: (json.loads(bad) if isinstance(bad, str) else bad, {})
            found = digest.find_signals(products, sales)
            digest.add_advice(found)
            assert all(c["by"] == "шаблон" and c["advice"] for c in found[:digest.SHOW])
            assert "типовые" in digest.render(found, sales, date)
    finally:
        digest.ask_llm = real
        os.environ.pop("LLM_KEY") if key is None else os.environ.update(LLM_KEY=key)

    good = (digest.ROOT / "data/sales.csv").read_text("utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        for broken in (good.replace(",31500,", ",,"), good.replace("LAMP-01", "LAMP-99"),
                       good + good.splitlines()[-1] + "\n", good.rsplit("\n", 2)[0]):
            path = Path(tmp) / "sales.csv"
            path.write_text(broken, "utf-8")
            try:
                digest.load(path, digest.ROOT / "data/products.csv")
            except SystemExit:
                continue
            raise AssertionError("битая таблица прошла")


def ask_many(prompt, runs):
    def one(_):
        start = time.time()
        try:
            answer, usage = digest.ask_llm(prompt)
        except (OSError, ValueError, KeyError, TypeError) as e:
            print("  сбой запроса:", type(e).__name__)
            answer, usage = None, {}
        return answer, time.time() - start, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
    with ThreadPoolExecutor(5) as pool:
        done = list(pool.map(one, range(runs)))
    print("  в среднем: {:.0f} с, {:.0f} токенов на вход, {:.0f} на выход".format(
        *(sum(d[i] for d in done) / runs for i in (1, 2, 3))))
    return [d[0] for d in done]


def raw_table(runs):
    """Отвергнутый вариант: сигналы и цифры ищет нейросеть по сырой таблице."""
    print(f"\nНейросеть считает сама, {runs} запусков")
    key = {"out": "остаток", "stock": "хватит на дней", "drop": "падение, %", "ads": "реклама от выручки, %"}
    want = {(s, "stock" if c["signals"] == ["out"] else c["signals"][0]): c["facts"][key[c["signals"][0]]]
            for s, c in cards.items()}
    root, exact, errors = digest.ROOT, 0, Counter()
    for answer in ask_many("\n".join((root / f).read_text("utf-8") for f in
                                     ("prompts/raw_table.md", "data/sales.csv", "data/products.csv")), runs):
        try:
            got = {(a["sku"], a["signal"]): float(a["value"]) for a in answer}
        except (KeyError, TypeError, ValueError):
            errors["ответ не в том формате"] += 1
            continue
        bad = ([f"пропуск {k[0]}" for k in want.keys() - got.keys()] + [f"лишний {k[0]}" for k in got.keys() - want.keys()]
               + [f"цифра {k[0]}" for k in want.keys() & got.keys() if abs(got[k] - want[k]) > 1])
        exact += not bad
        errors.update(bad)
    print(f"  полностью верно: {exact} из {runs}; ошибки: {dict(errors) or 'нет'}")


def advice(runs):
    print(f"\nСоветы по готовым цифрам, {runs} запусков × {len(cards)} товаров")
    result, lines = Counter(), []
    for answer in ask_many(digest.advice_prompt(list(cards.values())), runs):
        for s, c in cards.items():
            text = answer.get(s) if isinstance(answer, dict) else None
            problem = digest.check(c, text)
            result["отклонён" if problem else "принят"] += 1
            lines.append(f"  {s}: {text}" + (f"  [ОТКЛОНЁН: {problem}]" if problem else ""))
    print(f"  {dict(result)}\n  Смысл код не проверяет, прочитайте:\n" + "\n".join(sorted(lines)))


if __name__ == "__main__":
    test_rules()
    test_filter()
    test_week_cost()
    test_bad_days()
    print("Правила, фильтр и сбои: всё верно")
    if "--ai" in sys.argv:
        digest.load_env()
        runs = int(sys.argv[sys.argv.index("--ai") + 1])
        raw_table(runs)
        advice(runs)
