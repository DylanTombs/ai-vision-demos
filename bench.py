"""How fast is each YOLO11 size on this machine? CPU vs GPU (Apple MPS or CUDA), median latency.

Run: uv run python bench.py                 (writes docs/benchmark.md and docs/benchmark.png)
     uv run python bench.py --sizes n s --runs 50
Uses Ultralytics' bundled sample photo, so results are comparable between machines.
"""
import argparse
import platform
import statistics
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import torch
import ultralytics
from ultralytics import YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
MODELS_DIR = ROOT / "models"
SAMPLE = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
WARMUP = 5
DEVICE_COLOURS = {"cpu": "#257de0", "mps": "#f47230", "cuda": "#f47230"}
DEVICE_NAMES = {"cpu": "CPU", "mps": "Apple GPU (MPS)", "cuda": "NVIDIA GPU (CUDA)"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def devices():
    found = ["cpu"]
    if torch.backends.mps.is_available():
        found.append("mps")
    if torch.cuda.is_available():
        found.append("cuda")
    return found


def time_model(model, img, device, runs):
    """Median milliseconds per frame after a warmup."""
    for _ in range(WARMUP):
        model.predict(img, device=device, verbose=False)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        model.predict(img, device=device, verbose=False)
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def run(sizes, runs):
    img = cv2.imread(str(SAMPLE))
    if img is None:
        sys.exit(f"Sample image missing at {SAMPLE}; reinstall ultralytics.")
    results = []
    for size in sizes:
        model = YOLO(str(MODELS_DIR / f"yolo11{size}.pt"))
        for device in devices():
            ms = time_model(model, img, device, runs)
            results.append({"model": f"yolo11{size}", "device": device, "ms": ms, "fps": 1000 / ms})
            print(f"yolo11{size} on {device}: {ms:6.1f} ms  ({1000 / ms:5.1f} fps)", flush=True)
    return results


def write_table(results, path):
    machine = f"{platform.machine()} {platform.system()} ({platform.processor() or 'unknown cpu'})"
    lines = [f"Machine: {machine}, torch {torch.__version__}, ultralytics {ultralytics.__version__}", "",
             "| Model | Device | Median latency | FPS |", "|---|---|---:|---:|"]
    lines += [f"| {r['model']} | {r['device']} | {r['ms']:.1f} ms | {r['fps']:.1f} |" for r in results]
    path.write_text("\n".join(lines) + "\n")
    print(f"saved {path}")


def write_chart(results, path):
    models = list(dict.fromkeys(r["model"] for r in results))
    devs = list(dict.fromkeys(r["device"] for r in results))
    width = 0.8 / len(devs)
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for i, dev in enumerate(devs):
        xs = [m + (i - (len(devs) - 1) / 2) * width for m in range(len(models))]
        fps = [next(r["fps"] for r in results if r["model"] == mod and r["device"] == dev) for mod in models]
        bars = ax.bar(xs, fps, width * 0.92, color=DEVICE_COLOURS.get(dev, "#666666"), label=DEVICE_NAMES.get(dev, dev))
        ax.bar_label(bars, fmt="%.0f", padding=3, color=TEXT, fontsize=9)
    ax.set_xticks(range(len(models)), models)
    ax.set_title("YOLO11 detection speed (frames per second, higher is better)", loc="left",
                 color=TEXT, fontsize=12, fontweight="bold")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.legend(frameon=False, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    print(f"saved {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", nargs="+", default=["n", "s", "m"], choices=["n", "s", "m", "l", "x"])
    p.add_argument("--runs", type=int, default=30)
    args = p.parse_args()
    if args.runs < 1:
        sys.exit("--runs must be at least 1.")
    DOCS.mkdir(exist_ok=True)
    results = run(args.sizes, args.runs)
    write_table(results, DOCS / "benchmark.md")
    write_chart(results, DOCS / "benchmark.png")


if __name__ == "__main__":
    main()
