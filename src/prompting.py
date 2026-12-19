import json, random, re

FIELDS = ("product", "problem_type", "customer_request", "language")

VALID_VALUES = {
    "product": {
        "electronics", "accessories", "clothing", "footwear", "cosmetics",
        "home_appliance", "home_goods", "food_drink", "auto_goods",
        "kids_goods", "other", "unknown",
    },
    "problem_type": {"damaged", "wrong_item", "late_delivery"},
    "customer_request": {
        "refund", "replacement", "compensation", "delivery_update", "complaint_only",
    },
    "language": {"kk", "ru", "mixed"},
}

SYSTEM_PROMPT = (
    "You extract structured metadata from Kazakh/Russian e-commerce customer complaints.\n"
    "Return ONLY one valid JSON object with exactly these 4 keys and closed-set values:\n"
    "- product: electronics|accessories|clothing|footwear|cosmetics|home_appliance|"
    "home_goods|food_drink|auto_goods|kids_goods|other|unknown\n"
    "- problem_type: damaged|wrong_item|late_delivery (priority if multiple: damaged > wrong_item > late_delivery)\n"
    "- customer_request: refund|replacement|compensation|delivery_update|complaint_only\n"
    "- language: kk|ru|mixed\n"
    "Use product=\"unknown\" if the item category is not clear from the text. Output JSON only, no extra text."
)

def normalize_val(v) -> str:
    return re.sub(r"\s+", "_", str(v).strip().lower())

def label_to_json(label: dict) -> str:
    ordered = {k: normalize_val(label[k]) for k in FIELDS}
    return json.dumps(ordered, ensure_ascii=False)

def build_messages(text: str, shots=None, gold_label=None):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    if shots:
        for ex in shots:
            msgs.append({"role": "user", "content": ex["text"]})
            msgs.append({"role": "assistant", "content": label_to_json(ex["label"])})
    msgs.append({"role": "user", "content": text})
    if gold_label is not None:
        msgs.append({"role": "assistant", "content": label_to_json(gold_label)})
    return msgs

def sample_fewshot(train_rows: list, seed: int, k: int = 4) -> list:
    rng = random.Random(seed)
    # 4 примера из train с покрытием всех 3 классов и языков kk/ru/mixed
    targets = [
        ("damaged", "kk"),
        ("wrong_item", "mixed"),
        ("late_delivery", "ru"),
        ("damaged", "ru"),
    ][:k]
    picked, used_ids = [], set()
    for prob, lang in targets:
        pool = [
            r for r in train_rows
            if r["id"] not in used_ids
            and r["label"]["problem_type"] == prob
            and r["label"]["language"] == lang
            and len(r["text"]) <= 350
        ]
        if not pool:
            pool = [r for r in train_rows if r["id"] not in used_ids and len(r["text"]) <= 350]
        choice = rng.choice(pool)
        picked.append(choice)
        used_ids.add(choice["id"])
    return picked

def parse_prediction(raw_text: str):
    s = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    out = {}
    for k in FIELDS:
        if k not in obj or not isinstance(obj[k], str):
            return None
        out[k] = normalize_val(obj[k])
    return out

def score_one(pred_dict, gold_label: dict) -> dict:
    if pred_dict is None:
        return {"valid_json": 0, "exact_match": 0, **{f"acc_{k}": 0 for k in FIELDS}}
    res = {"valid_json": 1}
    all_ok = True
    for k in FIELDS:
        ok = int(pred_dict[k] == normalize_val(gold_label[k]))
        res[f"acc_{k}"] = ok
        all_ok = all_ok and bool(ok)
    res["exact_match"] = int(all_ok)
    return res
