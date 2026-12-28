# Checkpoints

Trained detectors are saved here by the training scripts (ignored by git, except this file).

Each folder holds:
- `detector.pt`: the trained head (and fine-tuned CLIP blocks, if any)
- `detector.json`: backbone name, method, held-out generators and validation metrics

The CLIP backbone itself is downloaded from Hugging Face when a detector is loaded, so a
linear-probe checkpoint is only a few kilobytes.
