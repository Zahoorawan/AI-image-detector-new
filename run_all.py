"""Run the whole project with one command.

    python run_all.py              quick run: uses the trained model in the repo
    python run_all.py --mode full  also downloads training data and trains a new model

Steps: 1) create a virtual environment (.venv) and install packages, 2) download test
images from Hugging Face, 3) [full mode] download training images and train, 4) evaluate
with every metric and plot, 5) start the web demo at http://127.0.0.1:7860.
Works on Windows, macOS and Linux. Only needs Python 3.10+ to start.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
VENV_PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

# Test sets: (name, manifest file, prepare_data arguments) for each mode.
TEST_SETS = {
    "quick": [
        ("OpenFake test", "test_openfake.csv",
         ["--source", "openfake", "--split", "test", "--per-generator", "15", "--n-real", "300",
          "--max-scan", "4000", "--num-shards", "3"]),
        ("OpenFake Reddit", "test_reddit.csv",
         ["--source", "openfake-reddit", "--split", "test", "--per-generator", "150",
          "--n-real", "150", "--max-scan", "1500", "--num-shards", "2"]),
    ],
    "full": [
        ("OpenFake test", "test_openfake.csv",
         ["--source", "openfake", "--split", "test", "--per-generator", "40", "--n-real", "1000",
          "--max-scan", "9000", "--num-shards", "4"]),
        ("Tiny-GenImage validation", "test_tiny.csv",
         ["--source", "tiny-genimage", "--split", "validation", "--per-generator", "60",
          "--n-real", "420", "--max-scan", "7000"]),
        ("OpenFake Reddit", "test_reddit.csv",
         ["--source", "openfake-reddit", "--split", "test", "--per-generator", "400",
          "--n-real", "400", "--max-scan", "4000", "--num-shards", "3"]),
    ],
}
TRAIN_SETS = [
    ("train_openfake.csv", ["--source", "openfake", "--split", "train", "--per-generator", "60",
                            "--n-real", "1800", "--max-scan", "14000", "--num-shards", "4"]),
    ("train_tiny.csv", ["--source", "tiny-genimage", "--split", "train", "--per-generator", "120",
                        "--n-real", "840", "--max-scan", "28000"]),
]


def banner(text):
    print("\n" + "=" * 70 + f"\n  {text}\n" + "=" * 70, flush=True)


def run(cmd, **kw):
    print("> " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT, **kw)


def setup_env(skip_install: bool):
    banner("Step 1/5: Python environment")
    if sys.version_info < (3, 10):
        sys.exit(f"Python 3.10 or newer is needed (you have {sys.version.split()[0]}).")
    if not VENV_PY.exists():
        print("Creating virtual environment in .venv ...")
        run([sys.executable, "-m", "venv", str(VENV)])
    req = (ROOT / "requirements.txt").read_bytes()
    stamp = VENV / ".requirements.sha1"
    digest = hashlib.sha1(req).hexdigest()
    if skip_install or (stamp.exists() and stamp.read_text() == digest):
        print("Packages already installed.")
        return
    print("Installing packages (first time only, a few minutes; PyTorch is the big one) ...")
    run([VENV_PY, "-m", "pip", "install", "--upgrade", "pip"])
    run([VENV_PY, "-m", "pip", "install", "-r", "requirements.txt"])
    stamp.write_text(digest)


def prepare(data: Path, manifest: str, args: list[str]):
    path = data / manifest
    if path.exists():
        print(f"Already downloaded: {manifest}")
        return path
    run([sys.executable, "-m", "detector.prepare_data", *args, "--out", data,
         "--manifest", path])
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["quick", "full"], default="quick",
                    help="quick: evaluate the saved model (default). full: retrain it too.")
    ap.add_argument("--data", default="data", help="Folder for downloaded images")
    ap.add_argument("--no-app", action="store_true", help="Don't start the web demo at the end")
    ap.add_argument("--no-robustness", action="store_true", help="Skip the JPEG/resize tests (faster)")
    ap.add_argument("--skip-install", action="store_true")
    ap.add_argument("--workers", type=int, default=2, help="Image loading processes")
    ap.add_argument("--inside-venv", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if not a.inside_venv:
        setup_env(a.skip_install)
        args = [a for a in sys.argv[1:]] + ["--inside-venv"]
        sys.exit(subprocess.run([str(VENV_PY), str(Path(__file__).resolve()), *args], cwd=ROOT).returncode)

    os.chdir(ROOT)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    t0 = time.time()
    data = (ROOT / a.data).resolve()
    data.mkdir(parents=True, exist_ok=True)

    banner("Step 2/5: download test images from Hugging Face")
    tests = [(name, prepare(data, m, args)) for name, m, args in TEST_SETS[a.mode]]

    checkpoint = ROOT / "checkpoints" / "probe"
    banner("Step 3/5: train")
    if a.mode == "full":
        manifests = [prepare(data, m, args) for m, args in TRAIN_SETS]
        feats = ROOT / "features" / "train.npz"
        if not feats.exists():
            run([sys.executable, "-m", "detector.features", "--manifest", *manifests,
                 "--aug-copies", "1", "--workers", a.workers, "--out", feats])
        checkpoint = ROOT / "checkpoints" / "probe_local"
        run([sys.executable, "-m", "detector.train_probe", "--features", feats, "--out", checkpoint])
    else:
        print("Quick mode: using the trained model already in checkpoints/probe "
              "(run with --mode full to retrain).")

    banner("Step 4/5: evaluate (accuracy, precision, recall, F1, confusion matrices, plots)")
    out = ROOT / "results" / ("report_full" if a.mode == "full" else "report_quick")
    cmd = [sys.executable, "-m", "detector.report", "--checkpoint", checkpoint, "--out", out,
           "--workers", a.workers, "--test", *[f"{n}={p}" for n, p in tests]]
    if a.no_robustness:
        cmd.append("--no-robustness")
    run(cmd)
    print(f"\nOpen {out / 'report.md'} in VS Code (Ctrl+Shift+V previews it with the plots).")
    print(f"Total time so far: {(time.time() - t0) / 60:.0f} min")

    if a.no_app:
        return
    banner("Step 5/5: web demo at http://127.0.0.1:7860  (press Ctrl+C to stop)")
    env = dict(os.environ, CHECKPOINT_DIR=str(checkpoint))
    run([sys.executable, "app/app.py"], env=env)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(f"\nA step failed (exit code {e.returncode}). The message above says why.")
    except KeyboardInterrupt:
        print("\nStopped.")
