from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw" / "eegmmidb"
OUTPUT_DIR = ROOT / "processed" / "eegmmidb" / "subjects"
FS = 160
EPOCH_SECONDS = 3
RUNS = (4, 8, 12)
CLASS_NAMES = ("left_fist", "right_fist")
BANDS = ((4, 8), (8, 13), (13, 30), (30, 40))


def read_subject(folder):
    """读取一名受试者的数据，按提示后 0–3 秒截取每个试次。"""
    trials, labels, runs = [], [], []
    channels = None
    for run in RUNS:
        path = folder / f"{folder.name}R{run:02d}.edf"
        raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
        raw.pick("eeg")
        if raw.info["sfreq"] != FS:
            raw.resample(FS, verbose="ERROR")
        channels = raw.ch_names
        # MNE 默认以伏特读取；转换为微伏，便于神经网络使用。
        signal = raw.get_data() * 1e6
        signal = sosfiltfilt(butter(4, [4, 40], btype="bandpass", fs=FS,
                                   output="sos"), signal, axis=-1)
        mapping = {"T1": 0, "T2": 1}
        for onset, duration, description in zip(raw.annotations.onset,
                                                raw.annotations.duration,
                                                raw.annotations.description):
            if description not in mapping or duration < EPOCH_SECONDS:
                continue
            start = raw.time_as_index(onset - raw.first_time, use_rounding=True)[0]
            trial = signal[:, start:start + FS * EPOCH_SECONDS]
            if trial.shape[1] == FS * EPOCH_SECONDS:
                trials.append(trial.astype(np.float32))
                labels.append(mapping[description])
                runs.append(run)
    return np.stack(trials), np.array(labels), np.array(runs), channels


def bandpower_features(x):
    """每个试次各通道的 theta、alpha、beta 和低 gamma 对数功率。"""
    frequencies, psd = welch(x, fs=FS, nperseg=FS * 2, axis=-1)
    powers = []
    for low, high in BANDS:
        selected = (frequencies >= low) & (frequencies < high)
        powers.append(np.trapezoid(psd[..., selected], frequencies[selected], axis=-1))
    return np.log10(np.maximum(np.stack(powers, axis=-1), 1e-12)).reshape(len(x), -1).astype(np.float32)


def main():
    folders = sorted(path for path in RAW_DIR.glob("S[0-9][0-9][0-9]") if path.is_dir())
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for folder in folders:
        print(f"处理 {folder.name}", flush=True)
        x, y, runs, channels = read_subject(folder)
        np.savez_compressed(OUTPUT_DIR / f"{folder.name}.npz", X=x,
                            features=bandpower_features(x), y=y,
                            subjects=np.full(len(y), folder.name), runs=runs,
                            channels=np.asarray(channels), fs=FS,
                            class_names=np.asarray(CLASS_NAMES), bands=np.asarray(BANDS))
    print(f"处理完成：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
