import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr

from src.demo import build_polite_reply, load_model
from src.prompting import build_messages, generate_one, parse_prediction

ADAPTER_ID = os.getenv("ADAPTER_ID", "Saidy/qwen25-1.5b-kz-ru-complaints")
MODEL, TOKENIZER, DEVICE = load_model(ADAPTER_ID)

EXAMPLES = [
    ["Мне прислали разбитый телефон. Хочу вернуть деньги."],
    ["Тапсырысым уақытында келген жоқ, қашан келеді?"],
    ["Мен заказ бердім, но товар не пришёл, қайтаруға бола ма?"],
]


def analyze(complaint: str):
    text = (complaint or "").strip()
    if not text:
        return "{}", "", 0.0, ""
    t0 = time.perf_counter()
    raw = generate_one(MODEL, TOKENIZER, build_messages(text), device=DEVICE, max_new_tokens=160)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    parsed = parse_prediction(raw)
    result = dict(parsed) if isinstance(parsed, dict) else {"error": "invalid_json"}
    result["reply"] = build_polite_reply(parsed)
    return json.dumps(result, ensure_ascii=False, indent=2), result["reply"], ms, raw


with gr.Blocks(title="Multilingual Customer Complaint Analysis") as demo:
    gr.Markdown("# Multilingual Customer Complaint Analysis\n`Qwen/Qwen2.5-1.5B-Instruct` · LoRA `r=32`")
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

    submit_btn.click(analyze, inputs=inp, outputs=[out_json, out_reply, out_ms, out_raw])
    clear_btn.click(lambda: ("", "{}", "", 0.0, ""), outputs=[inp, out_json, out_reply, out_ms, out_raw])

if __name__ == "__main__":
    demo.launch()
