"""从 PhysioNet 下载 EEGMMIDB 的运动想象实验。"""
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw" / "eegmmidb"
BASE_URL = "https://physionet.org/files/eegmmidb/1.0.0"
RUNS = (4, 8, 12)


def main():
    for number in range(1, 110):
        subject = f"S{number:03d}"
        folder = RAW_DIR / subject
        folder.mkdir(parents=True, exist_ok=True)
        for run in RUNS:
            filename = f"{subject}R{run:02d}.edf"
            target = folder / filename
            if target.exists():
                continue
            print(f"下载 {filename}", flush=True)
            temporary = target.with_suffix(".edf.part")
            urlretrieve(f"{BASE_URL}/{subject}/{filename}", temporary)
            temporary.replace(target)
    print(f"下载完成：{RAW_DIR}")


if __name__ == "__main__":
    main()
