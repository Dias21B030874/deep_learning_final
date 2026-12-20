import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


from src.prompting import build_messages, label_to_json, parse_prediction, score_one


def _load(path: str):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8")]


def test_splits_no_leakage():
    train = _load("data/train/train.jsonl")
    val = _load("data/val/val_gold.jsonl")
    test = _load("data/test/test_gold.jsonl")

    assert len(train) > 0
    assert len(val) == 98
    assert len(test) == 158

    for name_a, a, name_b, b in [
        ("train", train, "val", val),
        ("train", train, "test", test),
        ("val", val, "test", test),
    ]:
        ids_overlap = {r["id"] for r in a} & {r["id"] for r in b}
        texts_overlap = {r["text"].strip().lower() for r in a} & {r["text"].strip().lower() for r in b}
        assert not ids_overlap, f"ID leak between {name_a} and {name_b}: {ids_overlap}"
        assert not texts_overlap, f"Text leak between {name_a} and {name_b}"


def test_prompt_and_parser_roundtrip():
    gold = _load("data/val/val_gold.jsonl")[0]["label"]
    msgs = build_messages("Товар пришёл сломанным, прошу вернуть деньги")
    assert isinstance(msgs, list) and len(msgs) >= 2

    raw = label_to_json(gold)
    pred = parse_prediction(raw)
    assert pred == gold

    sc = score_one(pred, gold)
    assert sc["valid_json"] == 1.0
    assert sc["field_accuracy"] == 1.0
    assert sc["exact_match"] == 1.0
    assert not sc["invalid_values"]


def test_parser_and_scorer_handle_failures():
    gold = _load("data/val/val_gold.jsonl")[0]["label"]

    broken = parse_prediction("это вообще не json")
    sc_broken = score_one(broken, gold)
    assert sc_broken["valid_json"] == 0
    assert sc_broken["field_accuracy"] == 0.0

    hallucinated = dict(gold)
    hallucinated["product"] = "spaceship_out_of_schema"
    sc_hall = score_one(hallucinated, gold)
    assert sc_hall["valid_json"] == 1.0
    assert sc_hall["invalid_values"]
    assert sc_hall["field_accuracy"] < 1.0


def test_experiment_artifacts_present():
    runs = list(Path("runs").glob("*.json"))
    preds = list(Path("predictions").glob("*.jsonl"))
    assert len(runs) == 7
    assert len(preds) == 19
