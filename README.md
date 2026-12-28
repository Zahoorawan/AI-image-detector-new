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

**4. Honest testing.** Test images come from each dataset's own test split, never from
training data. OpenFake's test split uses newer generators than its train split (GPT-image-1.5
and 2, Midjourney 7, Nano Banana Pro, Seedream 5, Sora 2, Veo 3, Recraft, Z-Image and more)
and different real photos (DOCCI and ImageNet instead of LAION and Pexels), so every OpenFake
test result is on generators the detector never saw. From Tiny-GenImage, Midjourney v5 and
BigGAN are also kept out of training. The OpenFake test is repeated on JPEG-compressed
(quality 75 and 50) and half-size copies, and the detector is also tested on real and AI
images posted to Reddit.

## Results

First version: the **linear probe** in `checkpoints/probe/`, trained on 5,077 images
(77 generators plus real photos) sampled from OpenFake's train split and Tiny-GenImage,
with frozen CLIP ViT-L/14 features computed on a CPU. Threshold 0.5 throughout.

| Test set | Images | Balanced accuracy | Real photos correct | AI images caught | ROC AUC |
|---|---:|---:|---:|---:|---:|
| OpenFake test: 20 newer generators, all unseen | 1,715 | **82.9%** | 83.1% | 82.8% | 0.904 |
| Tiny-GenImage validation (GenImage generators) | 840 | 81.2% | 89.5% | 72.9% | 0.902 |
| OpenFake Reddit: images posted online, unseen | 800 | 82.5% | 76.2% | 88.8% | 0.916 |

### Full evaluation: precision, recall, F1 and plots

[`notebooks/evaluate_colab.ipynb`](notebooks/evaluate_colab.ipynb) runs the complete evaluation
and is saved with its results, so you can read it on GitHub or open it in Colab with the button
at its top. AI-generated is the positive class.

| Test set | Accuracy | Precision | Recall | F1 | Specificity | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| OpenFake test (unseen generators) | 83.0% | 77.8% | 82.8% | 80.2% | 83.1% | 0.904 |
| Tiny-GenImage validation | 81.2% | 87.4% | 72.9% | 79.5% | 89.5% | 0.902 |
| OpenFake Reddit | 82.5% | 78.9% | 88.8% | 83.5% | 76.2% | 0.916 |
| All three together (3,355 images) | 82.4% | 80.3% | 81.6% | 80.9% | 83.1% | 0.902 |

![Confusion matrices](results/figures/confusion_matrices.png)
![ROC and precision-recall curves](results/figures/roc_pr_curves.png)
![Accuracy per generator](results/figures/per_generator.png)

More plots (score distributions, threshold sweep, calibration, robustness) are in
[`results/figures/`](results/figures), and the numbers are in `results/*.csv`.

**Holding up after sharing** (OpenFake test, balanced accuracy): clean 82.9%, JPEG quality 75
84.4%, JPEG quality 50 82.8%, half size 80.8%. Compression barely changes the result, which
suggests the model is not relying on file format.

**By generator** (OpenFake test, share of AI images caught): Veo 3 97.5%, Seedream 5 97.5%,
Nano Banana Pro 97.1%, GPT-image-2 92.5%, Sora 2 87.5%, GPT-image-1.5 87.5%,
Midjourney 7 60.0%, Recraft v3 40.0%. Full tables:
[OpenFake test](results/openfake_test.md), [Tiny-GenImage](results/tiny_genimage_validation.md),
[Reddit](results/openfake_reddit_test.md).

What this shows: a small linear layer on CLIP features already catches most images from
generators it never saw, including 2025 models. Its weak spots are Midjourney 7, Recraft v3
and real photos from DOCCI (69.5% correct). The fine-tuning script, more training images and a
GPU run (see the Colab notebook) are the next steps to raise these numbers.

How these numbers were made:

```bash
python -m detector.prepare_data --source openfake --split train --per-generator 60 --n-real 1800 \
    --max-scan 14000 --num-shards 4 --out data --manifest data/train_openfake.csv
python -m detector.prepare_data --source tiny-genimage --split train --per-generator 120 \
    --n-real 840 --out data --manifest data/train_tiny.csv
python -m detector.features --manifest data/train_openfake.csv data/train_tiny.csv \
    --aug-copies 1 --out features/train.npz
python -m detector.train_probe --features features/train.npz --out checkpoints/probe
# test sets: openfake --split test (40 per generator, 1000 real),
# tiny-genimage --split validation (60 per generator, 420 real),
# openfake-reddit --split test (400 real, 400 AI)
python -m detector.evaluate --checkpoint checkpoints/probe --manifest data/test_openfake.csv --out results/openfake
```

## Quick start

### Run everything with one command (VS Code, Windows / macOS / Linux)

You need [Python 3.10–3.13](https://www.python.org/downloads/) and [Git](https://git-scm.com/downloads).

```bash
git clone https://github.com/Zahoorawan/AI-image-detector-new.git
cd AI-image-detector-new
python run_all.py
```

On Windows you can also double-click `run.bat`; on macOS/Linux run `./run.sh`.

`run_all.py` creates a `.venv`, installs the packages, downloads test images and the CLIP model
from Hugging Face, evaluates the saved model with every metric and plot (saved to
`results/report_quick/report.md`), then opens the web demo at http://127.0.0.1:7860.

| Option | What it does |
|---|---|
| `--mode full` | also downloads training images and trains a new model (`checkpoints/probe_local`) |
| `--no-app` | stop after the evaluation |
| `--no-robustness` | skip the JPEG/resize tests (faster) |

First run on a CPU laptop: about 5 minutes to install packages (~1 GB, mostly PyTorch),
2–5 minutes to download the CLIP model (1.7 GB) and test images (a few GB, not kept in memory),
then 10–30 minutes of scoring. `--mode full` adds about 1–2 hours. Later runs skip the
install and downloads.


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

### Check your own images now

The trained probe is included in the repo (6 KB; CLIP downloads on first use):

```bash
python -m detector.predict --checkpoint checkpoints/probe my_photo.jpg some_folder/
```

### Web demo

```bash
pip install gradio
python app/app.py          # uses checkpoints/probe by default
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
run_all.py           one command for setup, data, training, evaluation and demo
run.bat / run.sh     the same, for double-click on Windows / macOS / Linux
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
  report.py          CLI: full report with precision/recall/F1, confusion matrices and plots
  predict.py         CLI: check your own images
  metrics.py         accuracy, AUC, tables
checkpoints/probe/   the trained first version (linear probe)
results/             measured results tables
app/                 Gradio demo for a Hugging Face Space
notebooks/           Colab notebooks: training, and full evaluation with plots
tests/               offline smoke tests
```

## Limitations

- No detector is proof. Heavily edited images, screenshots of images, and brand-new
  generators can fool it, and very small or very compressed images carry little signal.
- The training sample is a small slice of OpenFake (about 4,200 of its 2.3 million training
  images), so many generators have only a few dozen examples. More data should help most.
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
