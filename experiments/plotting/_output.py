"""Output policy shared by the standalone scripts and plot.py."""
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent / "outputs"
CORE = ("01", "02", "03", "04", "05", "06", "07", "08", "09", "12", "14", "15", "16")
SINGLES = {"05-distribution-subjects", "07-channels-scores", "09-ablation"}


def want_single(stem):
    return stem in SINGLES or "--all" in sys.argv


def save_png(fig, stem, *, single=False, **kwargs):
    folder = OUT / ("single" if single else "combined")
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{stem}.png", dpi=600, facecolor="white", **kwargs)
