import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr
import spaces
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.demo import MODEL_ID, build_polite_reply
from src.prompting import build_messages, generate_one, parse_prediction

ADAPTER_ID = os.getenv("ADAPTER_ID", "Saidy/qwen25-1.5b-kz-ru-complaints")
_MODEL = None
_TOKENIZER = None

EXAMPLES = [
    ["Мне прислали разбитый телефон. Хочу вернуть деньги."],
    ["Тапсырысым уақытында келген жоқ, қашан келеді?"],
    ["Мен заказ бердім, но товар не пришёл, қайтаруға бола ма?"],
]


def _get_model_and_tokenizer():
    global _MODEL, _TOKENIZER
    if _MODEL is None or _TOKENIZER is None:
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
        model = PeftModel.from_pretrained(base, ADAPTER_ID).merge_and_unload()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device).eval()
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
        _MODEL, _TOKENIZER = model, tokenizer
    return _MODEL, _TOKENIZER


@spaces.GPU(duration=60)
def _run_inference(text: str) -> str:
    model, tokenizer = _get_model_and_tokenizer()
    device = next(model.parameters()).device.type
    return generate_one(
        model, tokenizer, build_messages(text), device=device, max_new_tokens=160
    )


def analyze(complaint: str):
    text = (complaint or "").strip()
    if not text:
        return "{}", "", 0.0, ""
    t0 = time.perf_counter()
    raw = _run_inference(text)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    parsed = parse_prediction(raw)
    result = dict(parsed) if isinstance(parsed, dict) else {"error": "invalid_json"}
    result["reply"] = build_polite_reply(parsed)
    return json.dumps(result, ensure_ascii=False, indent=2), result["reply"], ms, raw


with gr.Blocks(title="Multilingual Customer Complaint Analysis") as demo:
    gr.Markdown(
        "# Multilingual Customer Complaint Analysis\n"
        "`Qwen/Qwen2.5-1.5B-Instruct` · LoRA `r=32`"
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Textbox(
                label="Customer complaint",
                lines=4,
                placeholder="Введите жалобу на RU, KK или смешанном языке...",
            )
            with gr.Row():
                clear_btn = gr.Button("Clear")
                submit_btn = gr.Button("Submit", variant="primary")
            gr.Examples(examples=EXAMPLES, inputs=inp)
        with gr.Column():
            out_json = gr.Code(label="Structured JSON + Reply", language="json")
            out_reply = gr.Textbox(label="Polite reply", lines=3)
            out_ms = gr.Number(label="Latency (ms)")
            out_raw = gr.Textbox(label="Raw model output", lines=2)

    submit_btn.click(
        analyze, inputs=inp, outputs=[out_json, out_reply, out_ms, out_raw]
    )
    clear_btn.click(
        lambda: ("", "{}", "", 0.0, ""),
        outputs=[inp, out_json, out_reply, out_ms, out_raw],
    )

if __name__ == "__main__":
    demo.launch()
