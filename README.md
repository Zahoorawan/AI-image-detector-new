# AI Image Detector v2

Detects whether an image is a real photo or made by an AI image generator, including
today's generators such as GPT-image, Midjourney 6/7, Imagen 3/4, Flux, Stable Diffusion 3.5
and Ideogram.

This is a rebuild of my [first AI Image Detector](https://github.com/Zahoorawan/ai-image-detector),
which trained a small CNN on CIFAKE (32×32 images from one older Stable Diffusion model).
That model learned CIFAKE well but did not carry over to modern, full-size AI images.
Version 2 fixes the reasons why.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Zahoorawan/AI-image-detector-new/blob/main/notebooks/train_colab.ipynb)

## What changed from v1

| | v1 | v2 |
|---|---|---|
| Training data | CIFAKE: 1 generator, 32×32 images | OpenFake + Tiny-GenImage: dozens of generators, 2022–2025, full-size images |
| Model | 2-layer CNN trained from scratch | Pretrained **CLIP ViT-L/14** encoder with a real/fake head |
| Image size | 32×32 | 224×224 crops of images up to 512 px, five-crop averaging at prediction |
| Robustness | none | random JPEG compression, blur and resizing applied to both classes |
| Evaluation | single test split | separate test splits, **generators held out of training**, JPEG/resize stress tests, in-the-wild Reddit images |
| Demo | command line | Gradio web app, ready for a Hugging Face Space |

## How it works

**1. Data from many generators.** A detector only generalizes if it sees many kinds of
generators. Training data is sampled from:

- [**OpenFake**](https://huggingface.co/datasets/ComplexDataLab/OpenFake) (2025): real images from
  LAION, Pexels, DOCCI and ImageNet, and AI images from proprietary models (GPT-image,
  Midjourney 6/7, Imagen 3/4, Ideogram, Recraft, Flux 1.1 Pro, DALL·E 3, Grok) and open models
  (SD 1.x–3.5, SDXL, Flux 1/2, Qwen-Image, HiDream, Kolors, Playground and more).
- [**Tiny-GenImage**](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage): a 35k-image slice of
  the GenImage benchmark (ADM, BigGAN, GLIDE, Midjourney v5, SD 1.4/1.5, VQDM, Wukong).

**2. Removing shortcuts.** Many datasets store real photos as JPEGs and AI images as PNGs, so
a model can score well just by spotting the file format
([Grommelt et al., 2024](https://arxiv.org/abs/2403.17608)). Here every image is resized and
saved the same way, and training applies random JPEG compression, blur and rescaling to
real and AI images alike.

**3. A pretrained backbone.** CLIP has seen hundreds of millions of images, and a simple
classifier on its features separates real from generated images and transfers to unseen
generators ([UnivFD, Ojha et al., CVPR 2023](https://arxiv.org/abs/2302.10174)). Two training
modes:

- **Linear probe** (fast): frozen CLIP ViT-L/14 features + logistic regression. A few minutes
  on a GPU once features are extracted; the trained head is only a few kilobytes.
- **Fine-tune** (stronger): starts from the probe and trains the last 4 CLIP transformer
  blocks end to end with augmentation.

**4. Honest testing.** Test images come from each dataset's own test split. Some
generators (Midjourney 7, GPT-image-1.5, Imagen 4, Flux.2, Ideogram 3, Qwen-Image,
GenImage's Midjourney and BigGAN) are kept out of training, so results show how the detector
does on generators it has never seen. Every test is repeated on JPEG-compressed (quality 75
and 50) and half-size copies, and on Reddit images from OpenFake's in-the-wild set.

## Results

> **Not trained yet.** The numbers below will come from the first full run of the Colab
> notebook. No figures are filled in until they are measured.

| Model | Test set | Balanced accuracy | AUC | Unseen generators (balanced acc.) | JPEG 50 (balanced acc.) |
|---|---|---:|---:|---:|---:|
| Linear probe | OpenFake test | — | — | — | — |
| Linear probe | Tiny-GenImage validation | — | — | — | — |
| Linear probe | Reddit (in the wild) | — | — | — | — |
| Fine-tuned | OpenFake test | — | — | — | — |

`detector.evaluate` writes a full `results.md` per run, with per-generator accuracy.

## Quick start

### Train on Google Colab (free GPU)

Open `notebooks/train_colab.ipynb` with the badge above, pick a T4 GPU and run all cells.
It downloads the data, trains both models, evaluates them, and saves everything to your
Google Drive.

### Run locally

```bash
git clone https://github.com/Zahoorawan/AI-image-detector-new.git
cd AI-image-detector-new
pip install -r requirements.txt

# 1. Sample data (test data comes from a separate split)
python -m detector.prepare_data --source openfake --split train --per-generator 200 \
    --n-real 6000 --out data --manifest data/train_openfake.csv
python -m detector.prepare_data --source openfake --split test --per-generator 60 \
    --n-real 2000 --out data --manifest data/test_openfake.csv

# 2. Fast model: CLIP features + linear probe
python -m detector.features --manifest data/train_openfake.csv --aug-copies 1 --out features/train.npz
python -m detector.train_probe --features features/train.npz --out checkpoints/probe

# 3. Optional stronger model (GPU)
python -m detector.train_finetune --manifest data/train_openfake.csv \
    --init checkpoints/probe --out checkpoints/finetune --train-blocks 4 --epochs 3

# 4. Evaluate and predict
python -m detector.evaluate --checkpoint checkpoints/probe --manifest data/test_openfake.csv --out results/probe
python -m detector.predict --checkpoint checkpoints/probe my_photo.jpg some_folder/
```

You can also train on your own folders: `detector.data.manifest_from_folders(real_dir, fake_dir)`
builds a manifest from a `REAL/` and `FAKE/` folder, like the layout v1 used.

### Web demo

```bash
pip install gradio
CHECKPOINT_DIR=checkpoints/probe python app/app.py
```

`app/README.md` explains how to put the demo on a free Hugging Face Space, and the last
section of the Colab notebook does it in one step.

### Tests

```bash
pytest -q
```

The tests run the whole pipeline offline on synthetic images with a tiny random CLIP model.
They check that every step runs and connects; they say nothing about accuracy.

## Project structure

```
detector/
  config.py          data sources, backbone, held-out generators
  data.py            sampling from Hugging Face, manifests, PyTorch dataset
  augment.py         JPEG / blur / resize augmentation and CLIP preprocessing
  model.py           CLIP encoder + real/fake head, saving and loading
  prepare_data.py    CLI: download a balanced sample
  features.py        CLI: extract and cache CLIP features
  train_probe.py     CLI: linear probe (fast)
  train_finetune.py  CLI: fine-tune the last CLIP blocks (GPU)
  evaluate.py        CLI: per-generator, seen vs unseen, robustness
  predict.py         CLI: check your own images
  metrics.py         accuracy, AUC, tables
app/                 Gradio demo for a Hugging Face Space
notebooks/           Colab training notebook
tests/               offline smoke tests
```

## Limitations

- No detector is proof. Heavily edited images, screenshots of images, and brand-new
  generators can fool it, and very small or very compressed images carry little signal.
- The training sample is a slice of OpenFake, not all 3.4 TB, so some generators get only a
  few hundred examples.
- Real photos in the data come mostly from LAION, Pexels, DOCCI and ImageNet. Photos that
  look very different (medical scans, scanned documents) may be misjudged.

## Data licenses

OpenFake is CC-BY-NC-4.0 and Tiny-GenImage is CC-BY-NC-SA-4.0, so trained models are for
non-commercial, educational use. This code itself contains no images.

## References

- Ojha, Li, Lee. *Towards Universal Fake Image Detectors that Generalize Across Generative Models.* CVPR 2023.
- Livernoche et al. *OpenFake: An Open Dataset and Platform Toward Real-World Deepfake Detection.* 2025.
- Zhu et al. *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image.* NeurIPS 2023.
- Grommelt et al. *Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets.* 2024.
