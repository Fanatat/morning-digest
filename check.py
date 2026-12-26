"""Проверки. python3 check.py — правила и фильтр ответов ИИ, без сети и ключей.
python3 check.py --ai 10 — ещё и прогнать нейросеть 10 раз: советы и отвергнутый вариант,
где она считает сигналы сама (нужен LLM_KEY)."""
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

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
    assert cards["KNIFE-02"]["facts"]["реклама от выручки, %"] == 12  # 4990 / 41400
    # Ловушки: мелкий разброс, дорогая реклама при высокой марже, малый остаток при быстрой поставке
    assert not {"HOOK-11", "CANDLE-04", "BOX-09"} & set(cards)


def test_filter():
    pan, plaid = cards["PAN-07"], cards["PLAID-05"]
    assert digest.check(pan, "Похоже, дело в цене: была 1 900 ₽, стала 2 190 ₽. Верните прежнюю.") is None
    assert digest.check(pan, "Верните цену 1 990 ₽.")              # числа нет в данных
    assert digest.check(plaid, "Закажите поставку и увеличьте рекламу.")
    assert digest.check(plaid, "Закажите поставку, не увеличивайте рекламу.") is None
    assert digest.check(cards["MUG-12"], "Снизьте рекламу кружки 350 мл до 11% выручки.") is None  # 350 — из названия
    assert digest.check(pan, None) and digest.check(pan, "")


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
    print("Правила и фильтр: всё верно")
    if "--ai" in sys.argv:
        digest.load_env()
        runs = int(sys.argv[sys.argv.index("--ai") + 1])
        raw_table(runs)
        advice(runs)
