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
    ["Привезли наушники со сломанным креплением и без амбушюр, верните деньги пожалуйста."],
    ["Тапсырысым 6 күнге кешігіп жатыр, курьер мүлде хабарласпайды, қашан келеді?"],
    ["Заказ берген куртка вместо М размер S келіпті, алмастыруға бола ма?"],
    ["Крем баночкасы жарылып келіпті, коробкасы да бүлінген. Компенсация қарастырылған ба?"],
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
        return "{}", "", "—", ""
    t0 = time.perf_counter()
    raw = _run_inference(text)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    parsed = parse_prediction(raw)
    if isinstance(parsed, dict):
        status = f"Schema OK · {ms} ms"
        result = dict(parsed)
    else:
        status = f"Invalid JSON · {ms} ms"
        result = {"error": "invalid_json"}
    reply = build_polite_reply(parsed)
    return json.dumps(result, ensure_ascii=False, indent=2), reply, status, raw


with gr.Blocks(
    title="KZ/RU Complaint Triage · Qwen2.5-1.5B LoRA",
    theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
) as demo:
    gr.Markdown(
        "# KZ / RU E-commerce Complaint Triage\n"
        "**Model:** `Qwen/Qwen2.5-1.5B-Instruct` + LoRA (`r=32`) · "
        "**Test metrics:** `field_acc = 0.881` · `exact_match = 0.646` · `valid_json = 1.00`\n\n"
        "Двухэтапный пайплайн: **LoRA** извлекает строгий JSON по 4 полям, "
        "а вежливый ответ формируется **детерминированным шаблоном** (без выдуманных фактов и обещаний)."
    )

    with gr.Row():
        with gr.Column(scale=5):
            inp = gr.Textbox(
                label="Текст жалобы (RU / KK / mixed)",
                lines=5,
                placeholder="Вставьте обращение клиента...",
            )
            with gr.Row():
                clear_btn = gr.Button("Очистить")
                submit_btn = gr.Button("Разобрать жалобу", variant="primary")
            gr.Examples(label="Примеры обращений", examples=EXAMPLES, inputs=inp)

        with gr.Column(scale=5):
            out_status = gr.Textbox(label="Статус и задержка", interactive=False)
            out_json = gr.Code(label="Извлечённый JSON (4 поля)", language="json")
            out_reply = gr.Textbox(label="Черновик ответа клиенту (шаблон)", lines=3)
            with gr.Accordion("Raw model output", open=False):
                out_raw = gr.Textbox(label="Сырой вывод модели", lines=3)

    submit_btn.click(
        analyze, inputs=inp, outputs=[out_json, out_reply, out_status, out_raw]
    )
    clear_btn.click(
        lambda: ("", "{}", "", "—", ""),
        outputs=[inp, out_json, out_reply, out_status, out_raw],
    )

if __name__ == "__main__":
    demo.launch()
