import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.prompting import build_messages, generate_one, parse_prediction

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_ADAPTER = "adapters/lora_r32_seed42"

SAMPLE_COMPLAINTS = [
    ("RU", "Привезли наушники со сломанным креплением, верните деньги пожалуйста."),
    ("KK", "Тапсырысым 6 күнге кешігіп жатыр, қашан келетінін айтып беріңізші."),
    ("MIXED", "Заказ берген куртка вместо М размер S келіпті, алмастыруға бола ма?"),
]


def get_device_dtype():
    if torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        return "cuda", dtype
    return "cpu", torch.float32


def load_model(adapter_path: str):
    device, dtype = get_device_dtype()
    print(f"Loading {MODEL_ID} + {adapter_path} on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
    model = PeftModel.from_pretrained(base, adapter_path).merge_and_unload()
    model = model.to(device).eval()
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    return model, tokenizer, device


def predict(model, tokenizer, device: str, text: str, max_new_tokens: int = 160):
    t0 = time.perf_counter()
    raw = generate_one(
        model, tokenizer, build_messages(text), device=device, max_new_tokens=max_new_tokens
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    parsed = parse_prediction(raw)
    return parsed, raw, latency_ms


def main():
    ap = argparse.ArgumentParser(description="CLI demo for KZ/RU complaint JSON extraction")
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER, help="Local path or HF repo ID")
    ap.add_argument("--text", default=None, help="Single complaint text to classify")
    ap.add_argument("--examples", action="store_true", help="Run 3 built-in RU/KK/MIXED examples")
    args = ap.parse_args()

    model, tokenizer, device = load_model(args.adapter)

    if args.examples:
        for lang, text in SAMPLE_COMPLAINTS:
            parsed, raw, ms = predict(model, tokenizer, device, text)
            print(f"\n[{lang}] {text}")
            print(json.dumps(parsed, ensure_ascii=False, indent=2) if parsed else f"RAW: {raw}")
            print(f"Latency: {ms:.0f} ms")
        return

    if args.text:
        parsed, raw, ms = predict(model, tokenizer, device, args.text)
        print(json.dumps(parsed, ensure_ascii=False, indent=2) if parsed else f"RAW: {raw}")
        print(f"Latency: {ms:.0f} ms")
        return

    print("Interactive mode (empty line or Ctrl+C to quit):")
    while True:
        try:
            text = input("\nComplaint > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        parsed, raw, ms = predict(model, tokenizer, device, text)
        print(json.dumps(parsed, ensure_ascii=False, indent=2) if parsed else f"RAW: {raw}")
        print(f"Latency: {ms:.0f} ms")


if __name__ == "__main__":
    main()
