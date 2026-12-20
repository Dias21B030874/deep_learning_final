import json
import re
from collections import Counter
from pathlib import Path

IN_PATH = Path("data/raw/candidates_real.jsonl")
OUT_PATH = Path("data/raw/candidates_ecom.jsonl")

APP_NOISE = re.compile(
    r"қосымша|приложени|программ|ойын\b|игр[аыуе]\b|обновлен|жаңарт|парол|логин|"
    r"\bsms\b|\bсмс\b|код\s*кел|тіркел|регистрац|вылетает|скачат|жүкте|подписк|"
    r"сериал|фильм|официант|ресторан|кафе\b|қонақ\s*үй|отель|такси|водитель|"
    r"жүргізуші|тариф|мегабайт|кредит|ипотек|депозит|банкомат|терминал", re.IGNORECASE
)
ECOM_ANCHOR = re.compile(
    r"тауар|товар|затым|заттар|\bзат\b|заказ|тапсырыс|посылк|жеткіз|доставк|курьер|"
    r"сатушы|саудагер|дүкен|магазин|почт|пошта|каспи|kaspi|wildberries|вайлдбер|"
    r"озон|ozon|temu|aliexpress|алиэкспресс|pinduoduo|taobao|коробк|қаптама|"
    r"размер|өлшем|киім|көйлек|шалбар|аяқ\s*киім|кроссов|сапог|ботинк|чехол|"
    r"зарядк|наушник|құлаққап|пауэрбанк|павербанк|блендер|тостер|шампун|қайтар|возврат|брак", re.IGNORECASE
)

RE_REFUND = re.compile(r"верн[иу]\w*\s+деньг|возврат|открыл\w*\s+спор|ақша\w*\s+қайтар|қайтарып\s+бер", re.IGNORECASE)
RE_REPLACE = re.compile(r"замен|поменя|обмен|ауыстыр|басқасын\s+бер", re.IGNORECASE)
RE_COMP = re.compile(r"компенс|возмест|өтемақы|өтеп\s+бер", re.IGNORECASE)
RE_UPDATE = re.compile(r"где\s+(мо\w+\s+)?(посылк|заказ|товар)|когда\s+(прид|достав)|қашан\s+(кел|жет)|қайда\b", re.IGNORECASE)

def guess_request(t: str) -> str:
    if RE_REFUND.search(t): return "refund"
    if RE_REPLACE.search(t): return "replacement"
    if RE_COMP.search(t): return "compensation"
    if RE_UPDATE.search(t): return "delivery_update"
    return "complaint_only"

rows = [json.loads(l) for l in IN_PATH.open(encoding="utf-8")]
kept = []
for r in rows:
    t = r["text"]
    if r["dataset"] == "kazsandra" and (APP_NOISE.search(t) or not ECOM_ANCHOR.search(t)):
        continue
    r["auto_request"] = guess_request(t)
    kept.append(r)

with OUT_PATH.open("w", encoding="utf-8") as f:
    for r in kept:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"После e-commerce фильтра осталось: {len(kept)}")
print("\nПо (dataset, problem, lang):")
for k, v in sorted(Counter((r["dataset"], r["auto_problem"], r["auto_lang"]) for r in kept).items()):
    print(f"  {k}: {v}")

print("\nПо auto_request:")
for k, v in Counter(r["auto_request"] for r in kept).most_common():
    print(f"  {k}: {v}")

print("\n10 примеров из KazSAnDRA (проверка качества):")
for r in [x for x in kept if x["dataset"] == "kazsandra"][:10]:
    print(f"  [{r['auto_problem']}|{r['auto_lang']}|{r['auto_request']}] {r['text'][:120]}")
