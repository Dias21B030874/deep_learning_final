import json
import random
import re
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

random.seed(42)

TEST_PATH = Path("data/test/test_gold.jsonl")
KAZ_PATH = Path("data/raw/kazsandra_clean.jsonl")
ECOM_PATH = Path("data/raw/candidates_ecom.jsonl")
VAL_OUT = Path("data/val/val_gold.jsonl")
TRAIN_REAL_OUT = Path("data/train/train_real.jsonl")

# Строгие правила классов (чтобы убрать шум вроде «не то чтобы» или «жұмыс уақыты»)
KAZ_DROP = re.compile(r"жұмыс уақыты|мемлекеттік тілде|қазақша түсінбейді|басқасын қарап көру", re.IGNORECASE)

RU_DAMAGED = re.compile(
    r"брак\b|бракован|дыр[кч]|порван|рван|сломан|сломал|пятн[оа]|грязн|дефект|разош[её]лс|отвалил|не\s+работа|молния\s+слом|швы\s+крив", re.IGNORECASE
)
RU_WRONG = re.compile(
    r"прислали\s+(не\s+т[оу]|друг)|приш[её]л\s+не\s+тот|пришла\s+не\s+та|пришло\s+не\s+то|"
    r"вместо\s+\w+\s+прис|перепутал|не\s+тот\s+(цвет|размер|товар)|не\s+ту\s+(модель|вещь)|другой\s+(цвет|размер|товар)", re.IGNORECASE
)
RU_LATE = re.compile(
    r"(товар|заказ|посылк\w*)\s+(так\s+и\s+)?не\s+(приш[её]л|пришла|пришло|дош[её]л|дошла|получ)|"
    r"так\s+и\s+не\s+(приш[её]л|пришла|пришло|дош[её]л|дошла|получил)|очень\s+долг\w*\s+доставк|задерж\w*\s+доставк|потерял\w*\s+посылк", re.IGNORECASE
)

PROD_RULES = [
    ("electronics", r"телефон|айфон|смартфон|наушник|құлаққап|зарядк|павербанк|пауэрбанк|колонк|батаре|флешк|ноутбук|микрофон|экран|кабель|шнур|провод|переходник"),
    ("home_appliance", r"пылесос|шаңсорғыш|блендер|тостер|утюг|чайник|\bфен\b|миксер|холодильник|стиральн|микроволнов|бош\b|bosch"),
    ("footwear", r"сапог|ботинк|кроссов|туфл|кед[ыа]|босонож|обув|аяқ\s*киім|дутик|тапочк|сандал"),
    ("clothing", r"плать|кофт|блузк|юбк|брюк|джинс|куртк|пальто|майк|футболк|свитшот|толстовк|худи|пижам|шорт|свитер|рубашк|кардиган|комбинезон|костюм|лосин|леггинс|колгот|трус[ыи]|бюстгальт|лифчик|шалбар|көйлек|киім"),
    ("accessories", r"чехол|чехл|сумк|рюкзак|кошел|\bчасы\b|\bчасов\b|\bочки\b|\bочков\b|ремень|ремн|шарф|шапк|перчатк|браслет|серьг|кольц|цепочк|подвеск|держатель"),
    ("cosmetics", r"шампун|\bкрем\b|бальзам|тушь|помад|духи|парфюм|сыворотк|косметик|флакон"),
    ("home_goods", r"шкаф|кресл|матрас|подушк|одеял|постельн|полотенц|штор|ков[её]р|посуд|кружк|тарелк|кастрюл|сковород|жиһаз|пакет"),
    ("kids_goods", r"коляск|игрушк|подгузник|памперс|распашон"),
    ("auto_goods", r"дөңгелек|шин[аы]|авточех|автоковр"),
    ("food_drink", r"\bчай\b|\bкофе\b|шоколад|конфет"),
    ("other", r"сверл|инструмент|фанер|\bдсп\b|документ|книг[ауи]|кітап"),
]

def label_product(t: str) -> str:
    for cat, pat in PROD_RULES:
        if re.search(pat, t, re.IGNORECASE):
            return cat
    return "unknown"

def label_request(t: str) -> str:
    if re.search(r"компенс|возместит|өтемақы", t, re.IGNORECASE):
        return "compensation"
    if re.search(r"заменит|поменяй|обменя|пришлите\s+друг|вышлите\s+нов|нужна\s+замена|ауыстырып\s+бер", t, re.IGNORECASE):
        return "replacement"
    if re.search(r"где\s+(мо\w+\s+)?(посылк|заказ|товар)|когда\s+(прид|достав)|дайте\s+информаци|қашан\s+(кел|жет)|\bқайда\b", t, re.IGNORECASE):
        return "delivery_update"
    resolved = re.search(r"(деньги\s+вернули|вернули\s+деньги|вернули\s+средства|принял\s+возврат)", t, re.IGNORECASE)
    if re.search(r"верните\s+деньг|вернуть\s+деньг|прошу\s+возврат|хочу\s+вернуть|оформи\w*\s+возврат|подал\w*\s+на\s+возврат|деньги\s+не\s+вернул|қайтарам|қайтарып\s+бер|ақша\w*\s+қайтар", t, re.IGNORECASE) and not resolved:
        return "refund"
    return "complaint_only"

def label_ru_problem(t: str):
    if RU_DAMAGED.search(t): return "damaged"
    if RU_WRONG.search(t): return "wrong_item"
    if RU_LATE.search(t): return "late_delivery"
    return None

def max_sim(src_texts, ref_texts):
    if not src_texts or not ref_texts:
        return [0.0] * len(src_texts)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    vec.fit(src_texts + ref_texts)
    return cosine_similarity(vec.transform(src_texts), vec.transform(ref_texts)).max(axis=1)

# 1. Загрузка test
test_rows = [json.loads(l) for l in TEST_PATH.open(encoding="utf-8")]
test_texts = [r["text"].strip().lower() for r in test_rows]

# 2. Чистим KazSAnDRA
kaz_raw = [json.loads(l) for l in KAZ_PATH.open(encoding="utf-8")]
kaz_clean = []
for r in kaz_raw:
    t = r["text"].strip()
    if KAZ_DROP.search(t):
        continue
    kaz_clean.append({
        "source_platform": "kazsandra",
        "is_synthetic": False,
        "text": t,
        "label": {
            "product": label_product(t),
            "problem_type": r["auto_problem"],
            "customer_request": label_request(t),
            "language": r["auto_lang"],
        },
    })

# 3. Чистим RuReviews строго
ru_pool = {"damaged": [], "wrong_item": [], "late_delivery": []}
for l in ECOM_PATH.open(encoding="utf-8"):
    r = json.loads(l)
    if r["dataset"] != "rureviews":
        continue
    t = r["text"].strip()
    if not (25 <= len(t) <= 900):
        continue
    prob = label_ru_problem(t)
    if not prob:
        continue
    ru_pool[prob].append({
        "source_platform": "rureviews",
        "is_synthetic": False,
        "text": t,
        "label": {
            "product": label_product(t),
            "problem_type": prob,
            "customer_request": label_request(t),
            "language": "ru",
        },
    })

# 4. Делим KazSAnDRA примерно пополам между val и train (стратифицированно по problem_type)
val_rows, train_rows = [], []
for prob in ("damaged", "wrong_item", "late_delivery"):
    grp = [x for x in kaz_clean if x["label"]["problem_type"] == prob]
    random.shuffle(grp)
    cut = max(1, len(grp) // 2) if grp else 0
    val_rows.extend(grp[:cut])
    train_rows.extend(grp[cut:])

# 5. Добираем RuReviews: по 28 на класс в val (84 ru) и по 110 на класс в train (330 ru),
#    гарантируя долю не-complaint_only и долю product='unknown'
for prob in ("damaged", "wrong_item", "late_delivery"):
    grp = ru_pool[prob]
    random.shuffle(grp)
    # Приоритет: сохраняем редкие customer_request (refund/replacement/compensation/delivery_update)
    rare = [x for x in grp if x["label"]["customer_request"] != "complaint_only"]
    common_unk = [x for x in grp if x["label"]["customer_request"] == "complaint_only" and x["label"]["product"] == "unknown"]
    common_prod = [x for x in grp if x["label"]["customer_request"] == "complaint_only" and x["label"]["product"] != "unknown"]

    picked_val = rare[:6] + common_unk[:10] + common_prod[:12]
    picked_val_texts = {x["text"] for x in picked_val}
    rest = [x for x in grp if x["text"] not in picked_val_texts]

    r_rare = [x for x in rest if x["label"]["customer_request"] != "complaint_only"]
    r_unk = [x for x in rest if x["label"]["customer_request"] == "complaint_only" and x["label"]["product"] == "unknown"]
    r_prod = [x for x in rest if x["label"]["customer_request"] == "complaint_only" and x["label"]["product"] != "unknown"]
    picked_train = r_rare[:30] + r_unk[:40] + r_prod[:40]

    val_rows.extend(picked_val)
    train_rows.extend(picked_train)

# 6. Финальный leakage check: val vs test, train vs test, train vs val (< 0.85)
val_texts = [r["text"].lower() for r in val_rows]
v_vs_t = max_sim(val_texts, test_texts)
val_rows = [r for r, s in zip(val_rows, v_vs_t) if s < 0.85]
val_texts = [r["text"].lower() for r in val_rows]

tr_texts = [r["text"].lower() for r in train_rows]
tr_vs_t = max_sim(tr_texts, test_texts)
tr_vs_v = max_sim(tr_texts, val_texts)
train_rows = [r for r, st, sv in zip(train_rows, tr_vs_t, tr_vs_v) if st < 0.85 and sv < 0.85]

# Проставляем id и сохраняем
VAL_OUT.parent.mkdir(parents=True, exist_ok=True)
TRAIN_REAL_OUT.parent.mkdir(parents=True, exist_ok=True)

for idx, r in enumerate(val_rows, 1):
    r["id"] = f"val_{idx:03d}"
for idx, r in enumerate(train_rows, 1):
    r["id"] = f"train_real_{idx:03d}"

with VAL_OUT.open("w", encoding="utf-8") as f:
    for r in val_rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
with TRAIN_REAL_OUT.open("w", encoding="utf-8") as f:
    for r in train_rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")

for name, data in [("VAL (real only)", val_rows), ("TRAIN_REAL", train_rows)]:
    print(f"\n=== {name}: {len(data)} строк ===")
    print("  problem:", dict(Counter(r["label"]["problem_type"] for r in data)))
    print("  lang:   ", dict(Counter(r["label"]["language"] for r in data)))
    print("  request:", dict(Counter(r["label"]["customer_request"] for r in data)))
    print("  product:", dict(Counter(r["label"]["product"] for r in data).most_common(6)))
