"""Утренняя сводка по магазину: CSV → сигналы → советы ИИ → Telegram.

python3 digest.py --dry-run   показать сводку в терминале
python3 digest.py             отправить в Telegram
"""
import argparse
import csv
import html
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent

# Пороги. Почему такие — в README, раздел «Правила»
STOCK_BUFFER_DAYS = 2      # запас сверх срока поставки
DROP_SHARE = 0.30          # падение заказов к среднему за прошлые дни
ADS_SHARE_OF_MARGIN = 0.5  # какую часть маржи может съесть реклама
SHOW = 5                   # сколько товаров показать подробно

MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()


# ---------- данные ----------

def load(sales_path, products_path):
    with open(products_path, encoding="utf-8-sig") as f:
        products = {r["SKU"]: {"name": r["НАЗВАНИЕ"], "margin": float(r["МАРЖА_%"]) / 100,
                               "lead": int(r["ПОСТАВКА_ДНЕЙ"])} for r in csv.DictReader(f)}
    sales = {}
    with open(sales_path, encoding="utf-8-sig") as f:
        for n, r in enumerate(csv.DictReader(f), 2):
            try:
                day = dict(orders=int(r["ЗАКАЗЫ"]), revenue=float(r["ВЫРУЧКА"]),
                           ads=float(r["РЕКЛАМА"]), stock=int(r["ОСТАТОК"]))
            except (TypeError, ValueError):
                sys.exit(f"{sales_path}, строка {n}: пустое или нечисловое значение")
            if min(day.values()) < 0:
                sys.exit(f"{sales_path}, строка {n}: отрицательное число")
            if r["SKU"] not in products:
                sys.exit(f"{sales_path}, строка {n}: {r['SKU']} нет в справочнике товаров")
            if r["DATE"] in sales.setdefault(r["SKU"], {}):
                sys.exit(f"{sales_path}, строка {n}: {r['SKU']} за {r['DATE']} уже был")
            sales[r["SKU"]][r["DATE"]] = day
    dates = sorted({d for days in sales.values() for d in days})
    if len(dates) < 2:
        sys.exit("Нужно хотя бы два дня: иначе не с чем сравнивать")
    for sku, days in sales.items():
        if len(days) != len(dates):
            sys.exit(f"{sku}: есть данные не за все дни. Неполную выгрузку не разбираю")
    return products, {s: [d[x] for x in dates] for s, d in sales.items()}, dates[-1]


# ---------- разбор ----------

def analyse(sku, product, days):
    """Возвращает карточку товара с сигналами или None."""
    last, before = days[-1], days[:-1]
    # День, когда товар кончился, занижает спрос — в средние продажи его не берём
    full = [d for d in days if d["stock"] > 0] or days
    per_day = sum(d["orders"] for d in full) / len(full)
    profit = sum(d["revenue"] * product["margin"] - d["ads"] for d in full) / len(full)
    signals, facts, week_cost = [], {}, 0

    if last["stock"] == 0:
        signals.append("out")
        facts.update({"остаток": 0, "продавали в день, шт": round(per_day), "срок поставки после заказа, дней": product["lead"],
                      "реклама вчера, ₽": round(last["ads"])})
        week_cost = 7 * (max(profit, 0) + last["ads"])
    else:
        left = last["stock"] / per_day if per_day else math.inf
        if left < product["lead"] + STOCK_BUFFER_DAYS:
            signals.append("stock")
            facts.update({"остаток": last["stock"], "хватит на дней": math.floor(left),
                          "продаём в день, шт": round(per_day), "срок поставки после заказа, дней": product["lead"]})
            week_cost = max(week_cost, 7 * profit)

        base = sum(d["orders"] for d in before) / len(before)
        fall = base - last["orders"]
        # 2√n — обычный разброс при n заказах: 6 → 2 это ещё шум, 31 → 19 уже нет
        if base and fall >= DROP_SHARE * base and fall > 2 * math.sqrt(base):
            signals.append("drop")
            base_orders = sum(d["orders"] for d in before)
            base_price = sum(d["revenue"] for d in before) / base_orders
            facts.update({"заказов вчера": last["orders"], "заказов в день до этого": round(base),
                          "падение, %": round(100 * fall / base), "средняя цена до этого, ₽": round(base_price),
                          "реклама в день до этого, ₽": round(sum(d["ads"] for d in before) / len(before)),
                          "реклама вчера, ₽": round(last["ads"]), "остаток": last["stock"]})
            if last["orders"]:
                facts["средняя цена вчера, ₽"] = round(last["revenue"] / last["orders"])
            # Себестоимость штуки не меняется от цены на витрине: подняли цену — с каждой продажи остаётся больше
            unit_cost = base_price * (1 - product["margin"])
            earned = [d["revenue"] - d["orders"] * unit_cost - d["ads"] for d in days]
            week_cost = max(week_cost, 7 * (sum(earned[:-1]) / len(before) - earned[-1]))

        revenue, ads = sum(d["revenue"] for d in days), sum(d["ads"] for d in days)
        limit = revenue * product["margin"] * ADS_SHARE_OF_MARGIN
        if ads > limit:
            signals.append("ads")
            facts.update({"реклама от выручки, %": round(100 * ads / revenue) if revenue else 100,
                          "маржа до рекламы, %": round(100 * product["margin"]),
                          "наш предел рекламы, %": round(100 * product["margin"] * ADS_SHARE_OF_MARGIN)})
            week_cost = max(week_cost, 7 * (ads - limit) / len(days))

    if not signals:
        return None
    return {"sku": sku, "name": product["name"], "signals": signals, "facts": facts, "week_cost": round(week_cost, -2)}


def find_signals(products, sales):
    cards = [c for s, days in sales.items() if (c := analyse(s, products[s], days))]
    return sorted(cards, key=lambda c: -c["week_cost"])


# ---------- советы ИИ ----------

TEMPLATES = {
    "out": "Остановите рекламу и узнайте дату ближайшей поставки.",
    "stock": "Закажите поставку сегодня и не усиливайте рекламу до её прихода.",
    "drop": "Проверьте цену, отзывы, место в поиске и конкурентов.",
    "ads": "Снизьте ставки или отключите самые дорогие запросы.",
}


def numbers(text):
    text = re.sub(r"(?<=\d)[\s\u00a0\u202f](?=\d{3}(?!\d))", "", text)
    return {float(n.replace(",", ".")) for n in re.findall(r"\d+(?:[.,]\d+)?", text)}


def check(card, advice):
    """Причина отказа или None. Проверяет то, что можно проверить кодом; смысл совета — на людях."""
    if not isinstance(advice, str) or not advice.strip():
        return "нет совета"
    if len(advice) > 250:
        return "слишком длинно"
    known = {float(v) for v in card["facts"].values()} | numbers(card["name"])
    extra = numbers(advice.replace(card["sku"], "")) - known
    if extra:
        return "числа не из данных: " + ", ".join(f"{n:g}" for n in sorted(extra))
    if {"out", "stock"} & set(card["signals"]) and re.search(
            r"(?<!не )\b(увелич|усил|подним|добав|повыс)\w*\s+(?:(?!(?:и|а|но)\b)\w+\s+){0,3}(реклам|ставк|бюджет|продвижен|трафарет)"
            r"|\bне (останав|остано|сниж|сокращ|отключ)\w*\s+(\w+\s+)?реклам", advice.lower()):
        return "советует больше рекламы при нехватке товара"
    return None


def ask_llm(prompt):
    body = {"model": os.environ["LLM_MODEL"], "messages": [{"role": "user", "content": prompt}], "max_tokens": 8000}
    req = urllib.request.Request(os.environ["LLM_URL"].rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["LLM_KEY"]})
    with urllib.request.urlopen(req, timeout=60) as r:
        answer = json.load(r)
    text = answer["choices"][0]["message"]["content"]
    found = re.search(r"[\[{].*[\]}]", text, re.S)
    return json.loads(found.group() if found else text), answer.get("usage", {})


def advice_prompt(cards):
    data = {c["sku"]: {"товар": c["name"], "проблема": problem_lines(c), **c["facts"]} for c in cards}
    return (ROOT / "prompts/advice.md").read_text("utf-8") + json.dumps(data, ensure_ascii=False, indent=1)


def add_advice(cards):
    """Дописывает совет в карточки, которые покажем подробно. Не прошёл проверку или ИИ недоступен — берём типовой."""
    cards, answer, note = cards[:SHOW], {}, None
    if not os.environ.get("LLM_KEY"):
        note = "ключ нейросети не задан"
    elif cards:
        try:
            answer, _ = ask_llm(advice_prompt(cards))
            if not isinstance(answer, dict):
                answer, note = {}, "нейросеть ответила не в том формате"
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            note = f"нейросеть не ответила ({type(e).__name__})"
    for c in cards:
        problem = note or check(c, answer.get(c["sku"]))
        c["ai_answer"], c["rejected"] = answer.get(c["sku"]), problem
        c["advice"] = " ".join(TEMPLATES[s] for s in c["signals"]) if problem else c["ai_answer"].strip()
        c["by"] = "шаблон" if problem else "ИИ"


# ---------- сообщение ----------

def rub(n):
    return f"{n:,.0f}".replace(",", "\u00a0") + "\u00a0₽"


def problem_lines(c):
    f, out = c["facts"], []
    if "out" in c["signals"]:
        out.append("Закончился" + (f", а реклама идёт: {rub(f['реклама вчера, ₽'])} за вчера" if f["реклама вчера, ₽"] else ""))
    if "stock" in c["signals"]:
        out.append(f"Остатка на {f['хватит на дней']} дн., а новую поставку везти {f['срок поставки после заказа, дней']}")
    if "drop" in c["signals"]:
        out.append(f"Заказы упали на {f['падение, %']}%: {f['заказов вчера']} вместо {f['заказов в день до этого']}")
        price = (f"цена {rub(f['средняя цена вчера, ₽'])} (было {rub(f['средняя цена до этого, ₽'])})"
                 if "средняя цена вчера, ₽" in f else "продаж вчера не было")
        out.append(f"Контекст: {price}; реклама {rub(f['реклама вчера, ₽'])} (было {rub(f['реклама в день до этого, ₽'])})")
    if "ads" in c["signals"]:
        out.append(f"Реклама {f['реклама от выручки, %']}% выручки, наш предел {f['наш предел рекламы, %']}% (маржа {f['маржа до рекламы, %']}%)")
    return out


def render(cards, sales, date):
    _, m, d = date.split("-")
    total, revenue, ads = len(sales), *(sum(days[-1][k] for days in sales.values()) for k in ("revenue", "ads"))
    head = f"<b>Сводка за {int(d)} {MONTHS[int(m) - 1]}</b>\nВыручка {rub(revenue)}, реклама {rub(ads)}\n"
    if not cards:
        return head + f"Все товары ({total}) в норме, делать ничего не нужно."
    parts = [head + f"Требуют внимания: {len(cards)} из {total}. Сверху те, где промедление дороже."]
    for i, c in enumerate(cards[:SHOW], 1):
        parts.append(f"<b>{i}. {html.escape(c['name'])}</b> ({html.escape(c['sku'])})\n"
                     + "\n".join(problem_lines(c))
                     + f"\nНеделя без действий: около {rub(c['week_cost'])}\n→ {html.escape(c['advice'])}")
    if cards[SHOW:]:
        tail = [f"{html.escape(c['name'])} — {problem_lines(c)[0].lower()}" for c in cards[SHOW:2 * SHOW]]
        if cards[2 * SHOW:]:  # у сообщения Telegram предел 4096 знаков
            tail.append(f"и ещё товаров: {len(cards) - 2 * SHOW}")
        parts.append("Ещё: " + "; ".join(tail))
    if any(c.get("by") == "шаблон" for c in cards[:SHOW]):
        parts.append("<i>Часть советов типовые: ответ ИИ не получен или не прошёл проверку.</i>")
    return "\n\n".join(parts)


def send(text):
    token, chat = os.environ.get("TG_TOKEN"), os.environ.get("TG_CHAT")
    if not token or not chat:
        sys.exit("Заполните TG_TOKEN и TG_CHAT в .env или запустите с --dry-run")
    body = json.dumps({"chat_id": chat, "text": text, "parse_mode": "HTML"}).encode()
    req = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", body, {"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=30).close()
    except urllib.error.HTTPError as e:
        sys.exit(f"Telegram отказал: {json.load(e).get('description')}")
    except OSError as e:
        sys.exit(f"Telegram недоступен: {type(e).__name__}")


def load_env():
    path = ROOT / ".env"
    for line in path.read_text("utf-8").splitlines() if path.exists() else []:
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def main():
    p = argparse.ArgumentParser(description="Утренняя сводка по магазину")
    p.add_argument("--sales", default=ROOT / "data/sales.csv")
    p.add_argument("--products", default=ROOT / "data/products.csv")
    p.add_argument("--dry-run", action="store_true", help="не отправлять, показать в терминале")
    args = p.parse_args()
    load_env()

    products, sales, date = load(args.sales, args.products)
    cards = find_signals(products, sales)
    print(f"Данные за {date}: товаров {len(sales)}, с сигналами {len(cards)}")
    add_advice(cards)
    for c in cards[:SHOW]:
        print(f"  {c['sku']:<11}{'+'.join(c['signals']):<12}совет: {c['by']}" + (f" ({c['rejected']})" if c["rejected"] else ""))
    text = render(cards, sales, date)
    if args.dry_run:
        print("\n" + html.unescape(re.sub(r"</?[bi]>", "", text)))
        return
    out = ROOT / "results" / f"{date}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"date": date, "cards": cards, "message": text},
                              ensure_ascii=False, indent=2) + "\n", "utf-8")
    send(text)
    print("Отправлено в Telegram")


if __name__ == "__main__":
    main()
