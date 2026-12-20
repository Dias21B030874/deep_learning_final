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


def _badge(ok: bool, ms: float) -> str:
    if ok:
        return f"<span style='color:#0f766e;font-weight:600'>Valid JSON</span> · {ms} ms"
    return f"<span style='color:#b91c1c;font-weight:600'>Invalid JSON</span> · {ms} ms"


def analyze(complaint: str):
    text = (complaint or "").strip()
    if not text:
        return "{}", "", "—", ""
    t0 = time.perf_counter()
    raw = _run_inference(text)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    parsed = parse_prediction(raw)
    ok = isinstance(parsed, dict)
    result = dict(parsed) if ok else {"error": "invalid_json"}
    reply = build_polite_reply(parsed) if ok else ""
    status = _badge(ok, ms)
    return json.dumps(result, ensure_ascii=False, indent=2), reply, status, raw


CSS = """
.gradio-container { max-width: 1180px !important; }
#status-box { font-size: 14px; }
#reply-box textarea { background: #f8fafc; }
#json-box pre { font-size: 13px; }
footer { display: none !important; }
"""

with gr.Blocks(
    title="KZ/RU Complaint Triage · Qwen2.5-1.5B LoRA",
    theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
    css=CSS,
) as demo:
    gr.Markdown(
        "# KZ / RU E-commerce Complaint Triage\n"
        "**Model:** `Qwen/Qwen2.5-1.5B-Instruct` + LoRA (`r=32`) · "
        "**Test:** `field_acc 0.881` · `exact_match 0.646` · `valid_json 1.00`\n\n"
        "Two-stage pipeline: the LoRA model extracts strict JSON over four fields; "
        "the customer reply is a deterministic template with no invented facts or promises."
    )

    with gr.Row():
        with gr.Column(scale=5):
            inp = gr.Textbox(
                label="Complaint text (RU / KK / mixed)",
                lines=6,
                placeholder="Paste a customer complaint here...",
            )
            with gr.Row():
                clear_btn = gr.Button("Clear")
                submit_btn = gr.Button("Analyze", variant="primary")
            gr.Examples(label="Try an example", examples=EXAMPLES, inputs=inp)

        with gr.Column(scale=5):
            out_status = gr.HTML(value="—", elem_id="status-box")
            out_json = gr.Code(
                label="Extracted JSON (4 fields)",
                language="json",
                elem_id="json-box",
            )
            out_reply = gr.Textbox(
                label="Customer reply draft (template)",
                lines=3,
                elem_id="reply-box",
                interactive=False,
            )
            with gr.Accordion("Raw model output", open=False):
                out_raw = gr.Textbox(label="Raw output", lines=3)

    submit_btn.click(
        analyze,
        inputs=inp,
        outputs=[out_json, out_reply, out_status, out_raw],
    )
    clear_btn.click(
        lambda: ("", "{}", "", "—", ""),
        outputs=[inp, out_json, out_reply, out_status, out_raw],
    )

if __name__ == "__main__":
    demo.launch()