import json
import random
import re

import torch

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
    "Use product=\"unknown\" if the item category is not clear from the text.\n"
    "Output JSON only. Do not explain or wrap in markdown."
)

FEWSHOT_TARGETS = [
    ("damaged", "kk", "refund"),
    ("wrong_item", "mixed", "replacement"),
    ("late_delivery", "ru", "delivery_update"),
    ("damaged", "ru", "complaint_only"),
    ("late_delivery", "kk", "compensation"),
]


def normalize_val(v) -> str:
    s = str(v).strip().lower().strip(".,;:!?\"'`")
    s = re.sub(r"\s+", "_", s)
    return s.strip(".,;:!?\"'`")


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


def sample_fewshot(train_rows: list, seed: int, k: int = 5) -> list:
    assert len(train_rows) >= k, f"train_rows ({len(train_rows)}) < k ({k})"
    rng = random.Random(seed)
    short_rows = [r for r in train_rows if len(r["text"]) <= 350] or train_rows
    picked, used_ids = [], set()

    for prob, lang, req in FEWSHOT_TARGETS[:k]:
        pool = [
            r for r in short_rows
            if r["id"] not in used_ids
            and r["label"]["problem_type"] == prob
            and r["label"]["language"] == lang
            and r["label"]["customer_request"] == req
        ]
        if not pool:
            pool = [
                r for r in short_rows
                if r["id"] not in used_ids
                and r["label"]["problem_type"] == prob
                and r["label"]["language"] == lang
            ]
        if not pool:
            pool = [r for r in short_rows if r["id"] not in used_ids]
        choice = rng.choice(pool)
        picked.append(choice)
        used_ids.add(choice["id"])

    while len(picked) < k:
        rest = [r for r in short_rows if r["id"] not in used_ids]
        if not rest:
            break
        choice = rng.choice(rest)
        picked.append(choice)
        used_ids.add(choice["id"])

    return picked


def generate_one(
    model,
    tokenizer,
    messages: list,
    device: str,
    max_new_tokens: int = 160,
    max_length: int = 3072,
) -> str:
    assert messages[-1]["role"] == "user", "Inference messages must end with role='user'"
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
    in_len = int(inputs["input_ids"].shape[1])
    if in_len >= max_length - 64:
        print(f"[WARN] Prompt length {in_len} is near/at max_length={max_length}")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][in_len:], skip_special_tokens=True)


def parse_prediction(raw_text: str):
    s = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(obj, dict):
        return None
    out = {}
    for k in FIELDS:
        if k not in obj or not isinstance(obj[k], str):
            return None
        out[k] = normalize_val(obj[k])
    return out


def find_invalid_values(pred_dict) -> dict:
    if pred_dict is None:
        return {}
    return {k: pred_dict[k] for k in FIELDS if pred_dict[k] not in VALID_VALUES[k]}


def score_one(pred_dict, gold_label: dict) -> dict:
    if pred_dict is None:
        return {
            "valid_json": 0,
            "field_accuracy": 0.0,
            "exact_match": 0,
            "invalid_values": {},
            **{f"acc_{k}": 0 for k in FIELDS},
        }
    invalid = find_invalid_values(pred_dict)
    res = {"valid_json": 1, "invalid_values": invalid}
    for k in FIELDS:
        in_set = k not in invalid
        res[f"acc_{k}"] = int(in_set and pred_dict[k] == normalize_val(gold_label[k]))
    res["field_accuracy"] = sum(res[f"acc_{k}"] for k in FIELDS) / len(FIELDS)
    res["exact_match"] = int(res["field_accuracy"] == 1.0)
    return res
