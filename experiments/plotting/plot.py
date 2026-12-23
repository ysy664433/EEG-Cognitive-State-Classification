"""Build the presentation set. Use --all for every group and panel."""
from pathlib import Path
import runpy
import sys

from _output import CORE, OUT, SINGLES


def archive_previous():
    """Keep older exports out of the current presentation folders."""
    stems = {
        "01-hyperparameter", "02-training", "03-fbcsp", "03-fbcsp-linear",
        "03-fbcsp-rbf", "04-comparison", "05-distribution", "06-time-window",
        "07-channels", "08-frequency", "09-ablation", "10-stability",
        "11-selection", "12-efficiency", "13-generalization",
    }
    panels = {
        "04-comparison": ("ba", "acc", "f1", "auc"),
        "05-distribution": ("subjects", "paired"),
        "06-time-window": ("shift", "seconds"),
        "07-channels": ("full", "motor", "posterior", "central", "scores"),
        "08-frequency": ("bands", "recall"),
        "10-stability": ("mean", "range"),
        "11-selection": ("shallow", "eegnet", "fbcsp"),
        "12-efficiency": ("size", "cpu", "training"),
        "13-generalization": ("shallow", "eegnet", "fbcsp"),
        "15-internal": ("shallow", "eegnet", "fbcsp_svm"),
    }
    stems.update(f"{stem}-{key}" for stem, keys in panels.items() for key in keys)
    for model in ("shallow", "eegnet"):
        stems.update((f"01-{model}-selection", f"02-{model}-accuracy", f"02-{model}-loss"))
    stems.update(f"03-fbcsp-{kernel}-{bank}" for kernel in ("linear", "rbf")
                 for bank in ("standard", "equal4", "motor"))

    files = [p for p in OUT.glob("*") if p.is_file() and p.stem in stems
             and p.suffix.lower() in {".png", ".svg", ".pdf"}]
    if "--all" not in sys.argv:
        files.extend(p for p in (OUT / "single").glob("*.png")
                     if p.stem in stems and p.stem not in SINGLES)
        files.extend(p for p in (OUT / "combined").glob("*.png")
                     if p.stem in stems and p.stem[:2] not in CORE)
    for path in files:
        target = OUT.parent / "archive" / path.relative_to(OUT)
        target.parent.mkdir(parents=True, exist_ok=True)
        destination = target
        version = 1
        while destination.exists():
            destination = target.with_name(f"{path.stem}-{version}{path.suffix}")
            version += 1
        path.rename(destination)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    for script in sorted(folder.glob("[0-9][0-9]_*.py")):
        if script.name == "14_shallow.py":
            for mode in ("fixed", "retrain"):
                table = folder.parent / "shallow_study" / "outputs" / mode / "all-all" / "subjects.csv"
                if table.exists():
                    print(script.name, mode, flush=True)
                    runpy.run_path(str(script))["plot"](mode)
            continue
        if script.name[:2] in CORE or "--all" in sys.argv:
            print(script.name, flush=True)
            runpy.run_path(str(script), run_name="__main__")
    archive_previous()
