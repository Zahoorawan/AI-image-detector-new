---
title: AI Image Detector
emoji: 🔍
colorFrom: indigo
colorTo: pink
sdk: gradio
app_file: app.py
pinned: false
license: cc-by-nc-4.0
---

# AI Image Detector (Hugging Face Space)

This folder becomes a Hugging Face Space. To set it up:

1. Create a free account at huggingface.co and a new Space with the **Gradio** SDK.
2. Upload these files to the Space: `app.py`, `requirements.txt`, this `README.md`,
   the whole `detector/` folder from the repo, and your trained checkpoint folder
   renamed to `checkpoint/` (with `detector.pt` and `detector.json` inside).
3. The Space builds and starts on its own. The free CPU tier is enough.

The Colab notebook in `notebooks/` has a cell that does all of this for you once you
paste a Hugging Face access token.

The license is non-commercial because the training data (OpenFake, Tiny-GenImage) is.
