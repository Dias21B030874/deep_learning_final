import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

RAW_DIR = Path("data/raw")
TEST_PATH = Path("data/test/test_gold.jsonl")
OUT_PATH = RAW_DIR / "kazsandra_clean.jsonl"

RE_DAMAGED = re.compile(
    r"сынық|сынып|сынды|істемей|истемей|жасамай|бүлінген|заряд\s*(алмай|бермей)|езіліп|жыртық|жыртыл|ақау|"
    r"сломал|сломан|не\s+работа|не\s+включа|не\s+заряжа|разбит|трещин|порван|дефект|пот[её]к|протека|"
    r"брак\s*(товар|тауар|зат|кел|екен|шық)", re.IGNORECASE
)
RE_WRONG = re.compile(
    r"басқа\s*(товар|тауар|зат|модель|түс|размер|нәрсе)|орнына\s+(басқа|бөлек|өзге)|ауысып|қате\s+сал|басқасын|"
    r"не\s+тот|не\s+та\b|другой\s+(цвет|размер|товар)|вместо\s|перепутал", re.IGNORECASE
)
RE_LATE = re.compile(
    r"кешік|кешіг|жоғал|ұзақ\s+(күт|кел|жет)|"
    r"(зат\w*|товар\w*|тауар\w*|заказ\w*|тапсырыс\w*|посылк\w*)\s+[\w\s]{0,20}(келмеді|келмей|жетпеді|жетпей)|"
    r"задерж|опозда|долго\s+(ш[её]л|шла|шло|шли|вез|едет|ждат|доставля)|не\s+(приш[её]л|пришла|доставил)|потерял", re.IGNORECASE
)
NOISE = re.compile(
    r"қосымша|приложени|программ|ойын\b|игр[аыуе]\b|обновлен|жаңарт|парол|логин|\bsms\b|\bсмс\b|тіркел|вылетает|скачат|жүкте|"
    r"сериал|фильм|официант|ресторан|кафе\b|қонақ\s*үй|отель|такси|водитель|тариф|мегабайт|кредит|ипотек|банкомат|"
    r"теле\s*2|tele2|beeline|билайн|актив|activ|altel|алтел|интернет|қуырдақ|ауызашар|марвин|меломан", re.IGNORECASE
)
ECOM = re.compile(
    r"тауар|товар|затым|заттар|заказ|тапсырыс|посылк|жеткіз|доставк|курьер|сатушы|саудагер|почт|пошта|"
    r"каспи|kaspi|wildberries|озон|ozon|temu|aliexpress|pinduoduo|taobao|коробк|қаптама|"
    r"размер|өлшем|киім|көйлек|шалбар|аяқ\s*киім|кроссов|сапог|ботинк|чехол|зарядк|наушник|құлаққап|пауэрбанк|блендер|тостер|шампун", re.IGNORECASE
)
KK_CHARS = re.compile(r"[әғқңөұүһі]", re.IGNORECASE)
KK_WORDS = re.compile(r"\b(жоқ|емес|өте|нашар|жақсы|зат|келді|болды|алдым|берді|үшін|керек|бар|деп|мен|сіз)\b", re.IGNORECASE)
RU_WORDS = re.compile(r"\b(очень|товар|приш[её]л|пришла|заказ|деньги|возврат|просто|вообще|работает|качество|нет|но|или|для)\b", re.IGNORECASE)

def read_csv_auto(p: Path) -> pd.DataFrame:
    line = p.open("r", encoding="utf-8", errors="ignore").readline()
    sep = "\t" if "\t" in line else (";" if line.count(";") > line.count(",") else ",")
    return pd.read_csv(p, sep=sep, on_bad_lines="skip", low_memory=False)

def guess_lang(t: str) -> str:
    k = bool(KK_CHARS.search(t) or KK_WORDS.search(t))
    r = bool(RU_WORDS.search(t))
    return "mixed" if (k and r) else ("kk" if k else "ru")

def guess_prob(t: str):
    if RE_DAMAGED.search(t): return "damaged"
    if RE_WRONG.search(t): return "wrong_item"
    if RE_LATE.search(t) and not re.search(r"сай\s+келме|сәйкес\s+келме|шақ\s+келме|ақша\w*\s+жетпе", t, re.IGNORECASE):
        return "late_delivery"
    return None

test_texts = [json.loads(l)["text"].strip().lower() for l in TEST_PATH.open(encoding="utf-8")]
test_set = set(test_texts)

seen, rows = set(), []
for p in sorted(RAW_DIR.rglob("*.csv")):
    if "rureview" in p.name.lower():
        continue
    df = read_csv_auto(p)
    cols = {c.lower().strip(): c for c in df.columns}
    if "domain" in cols:
        dom = df[cols["domain"]].astype(str).str.lower()
        df = df[dom.isin({"market", "mapping"})]
    vals = pd.to_numeric(df[cols["label"]], errors="coerce")
    # pc-файлы: 0=neg, 1=pos; sc-файлы: 1..5 звёзд -> берём 1-2
    df = df[vals == 0] if vals.max() <= 1 else df[vals <= 2]

    tcol = cols["text"]
    for raw, dname in zip(df[tcol].dropna().astype(str), df[cols["domain"]].astype(str)):
        t = re.sub(r"\s+", " ", raw).strip()
        if not (20 <= len(t) <= 1500): continue
        low = t.lower()
        if low in seen or low in test_set or NOISE.search(t): continue
        if dname == "mapping" and not re.search(r"посылк|почт|пошта|курьер|доставк|жеткіз|тапсырыс|заказ|тауар|товар", t, re.IGNORECASE):
            continue
        if dname == "market" and not ECOM.search(t):
            continue
        prob = guess_prob(t)
        if not prob: continue
        seen.add(low)
        rows.append({"dataset": "kazsandra", "domain": dname, "text": t, "auto_problem": prob, "auto_lang": guess_lang(t)})

if rows:
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    vec.fit(test_texts + [r["text"].lower() for r in rows])
    sims = cosine_similarity(vec.transform([r["text"].lower() for r in rows]), vec.transform(test_texts)).max(axis=1)
    rows = [r for r, s in zip(rows, sims) if s < 0.90]

with OUT_PATH.open("w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"Чистых негативных жалоб из KazSAnDRA: {len(rows)}")
print("Распределение:", dict(Counter((r["auto_problem"], r["auto_lang"]) for r in rows)))
print("\n10 примеров:")
for r in rows[:10]:
    print(f"  [{r['domain']}|{r['auto_problem']}|{r['auto_lang']}] {r['text'][:120]}")
