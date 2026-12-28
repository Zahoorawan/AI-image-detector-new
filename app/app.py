"""Gradio demo: upload an image and see how likely it is to be AI-generated.

Runs locally from the repo, or as a Hugging Face Space (see app/README.md).
The checkpoint is read from CHECKPOINT_DIR, or downloaded from the Hugging Face
model repo named in MODEL_REPO.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import gradio as gr

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):  # works from the repo and inside a Space
    if (p / "detector").is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from detector.predict import Predictor  # noqa: E402


def find_checkpoint() -> str:
    local = os.environ.get("CHECKPOINT_DIR")
    if local:
        return local
    for cand in (HERE / "checkpoint", HERE.parent / "checkpoints" / "finetune",
                 HERE.parent / "checkpoints" / "probe"):
        if (cand / "detector.json").exists():
            return str(cand)
    repo = os.environ.get("MODEL_REPO")
    if repo:
        from huggingface_hub import snapshot_download
        return snapshot_download(repo_id=repo)
    raise SystemExit("No checkpoint found. Set CHECKPOINT_DIR or MODEL_REPO, "
                     "or train one first (see README).")


predictor = Predictor(find_checkpoint())
info = predictor.info
metrics = info.get("metrics", {})


def classify(image):
    if image is None:
        return None, ""
    p = predictor.prob_ai(image)
    verdict = predictor.label(p)
    confidence = p if verdict == "AI-generated" else 1 - p
    note = (f"**{verdict}** ({confidence * 100:.0f}% confident).\n\n"
            "This is a statistical guess, not proof. Heavy editing, screenshots and very "
            "new generators can fool any detector.")
    return {"AI-generated": p, "Real": 1 - p}, note


about = f"""
Detector: **{info.get('method', 'CLIP-based detector')}** on `{info.get('backbone')}`.
Trained on {len(info.get('trained_on_generators', []))} image generators.
Source code: [AI-image-detector-new on GitHub](https://github.com/Zahoorawan/AI-image-detector-new).
"""

with gr.Blocks(title="AI Image Detector") as demo:
    gr.Markdown("# AI Image Detector\nUpload an image to check whether it looks real "
                "or AI-generated.")
    with gr.Row():
        inp = gr.Image(type="pil", label="Image")
        with gr.Column():
            out = gr.Label(num_top_classes=2, label="Prediction")
            msg = gr.Markdown()
    gr.Button("Check image", variant="primary").click(classify, inp, [out, msg])
    inp.upload(classify, inp, [out, msg])
    gr.Markdown(about)

if __name__ == "__main__":
    demo.launch()
