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


def _badge(ok: bool, ms: float | None = None) -> str:
    if ms is None:
        return "<div class='triage-badge triage-idle'><span class='dot'></span><span>Ready</span></div>"
    if ok:
        return (
            "<div class='triage-badge triage-ok'>"
            f"<span class='dot'></span><span>Valid JSON</span><span class='sep'>·</span><span>{ms} ms</span>"
            "</div>"
        )
    return (
        "<div class='triage-badge triage-err'>"
        f"<span class='dot'></span><span>Invalid JSON</span><span class='sep'>·</span><span>{ms} ms</span>"
        "</div>"
    )


def analyze(complaint: str):
    text = (complaint or "").strip()
    if not text:
        return "{}", "", _badge(True, None), ""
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
.gradio-container {
  max-width: 1200px !important;
  margin: 0 auto !important;
  padding-top: 18px !important;
}
.hero-header {
  padding: 16px 20px;
  border-radius: 14px;
  border: 1px solid rgba(148, 163, 184, 0.25);
  background: rgba(15, 118, 110, 0.08);
  margin-bottom: 16px;
}
.hero-header h1 {
  margin: 0 0 6px 0 !important;
  font-size: 24px !important;
  line-height: 1.25 !important;
}
.hero-sub {
  margin: 0;
  font-size: 13.5px;
  line-height: 1.5;
  opacity: 0.9;
}
.status-row {
  display: flex;
  align-items: center;
  justify-content: flex-start;
  margin-top: 10px;
  min-height: 30px;
}
.triage-badge {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 5px 12px;
  border-radius: 999px;
  font-size: 12.5px;
  font-weight: 600;
  border: 1px solid transparent;
}
.triage-ok {
  color: #5eead4;
  background: rgba(15, 118, 110, 0.22);
  border-color: rgba(94, 234, 212, 0.35);
}
.triage-err {
  color: #fca5a5;
  background: rgba(185, 28, 28, 0.24);
  border-color: rgba(252, 165, 165, 0.35);
}
.triage-idle {
  color: #cbd5e1;
  background: rgba(148, 163, 184, 0.14);
  border-color: rgba(148, 163, 184, 0.25);
}
.triage-badge .dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: currentColor;
}
.triage-badge .sep { opacity: 0.6; }

#json-box, #json-box .cm-editor, #json-box pre {
  min-height: 170px !important;
  border-radius: 10px !important;
}
#reply-box textarea {
  min-height: 108px !important;
  font-size: 14.5px !important;
  line-height: 1.55 !important;
  padding: 12px 14px !important;
  border-radius: 10px !important;
}
#raw-box textarea {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace !important;
  font-size: 12.5px !important;
  line-height: 1.45 !important;
}
.gr-examples .table-wrap {
  border-radius: 10px !important;
}
footer { display: none !important; }
"""

with gr.Blocks(
    title="KZ/RU Complaint Triage · Qwen2.5-1.5B LoRA",
    theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
    css=CSS,
) as demo:
    gr.HTML(
        "<div class='hero-header'>"
        "<h1>KZ / RU E-commerce Complaint Triage</h1>"
        "<p class='hero-sub'>"
        "<b>Model:</b> <code>Qwen/Qwen2.5-1.5B-Instruct</code> + LoRA (<code>r=32</code>) · "
        "<b>Test:</b> <code>field_acc 0.881</code> · <code>exact_match 0.646</code> · <code>valid_json 1.00</code><br>"
        "Two-stage pipeline: LoRA extracts strict 4-field JSON; the reply is a deterministic template without invented facts."
        "</p>"
        "</div>"
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            inp = gr.Textbox(
                label="Complaint text (RU / KK / mixed)",
                lines=6,
                placeholder="Paste a customer complaint here...",
            )
            with gr.Row():
                clear_btn = gr.Button("Clear", scale=1)
                submit_btn = gr.Button("Analyze", variant="primary", scale=2)
            with gr.Row(elem_classes=["status-row"]):
                out_status = gr.HTML(value=_badge(True, None), elem_id="status-box")
            gr.Examples(label="Try an example", examples=EXAMPLES, inputs=inp)

        with gr.Column(scale=5):
            out_json = gr.Code(
                label="Extracted JSON (4 fields)",
                language="json",
                elem_id="json-box",
            )
            out_reply = gr.Textbox(
                label="Customer reply draft (template)",
                lines=4,
                elem_id="reply-box",
                interactive=False,
            )
            with gr.Accordion("Raw model output", open=False):
                out_raw = gr.Textbox(
                    show_label=False,
                    lines=3,
                    elem_id="raw-box",
                    interactive=False,
                )

    submit_btn.click(
        analyze,
        inputs=inp,
        outputs=[out_json, out_reply, out_status, out_raw],
    )
    clear_btn.click(
        lambda: ("", "{}", _badge(True, None), ""),
        outputs=[inp, out_json, out_status, out_raw],
    )

if __name__ == "__main__":
    demo.launch()
