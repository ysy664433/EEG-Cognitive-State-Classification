"""生成小规模随机数据并串联各入口，只做功能检查。"""
import subprocess
import sys
from datetime import datetime
import numpy as np
import config as cfg

if __name__ == "__main__":
    name = "demo_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = cfg.ROOT / ".demo_data" / name
    folder.mkdir(parents=True)
    rng = np.random.default_rng(42)
    for i, split in enumerate(["train", "val", "test"]):
        y = np.arange(16) % 2
        x = rng.normal(size=(len(y), cfg.MODEL["n_chans"], cfg.MODEL["n_times"])).astype("float32")
        np.savez(folder / (split+".npz"), X=x, y=y, subject_ids=np.full(len(y), i))
    np.save(folder / "one.npy", x[0])
    for cmd in [["train.py","--data",str(folder),"--epochs","3","--batch_size","8"],
                ["test.py","--data",str(folder)], ["predict.py",str(folder / "one.npy")],
                ["-m","tools.plot"]]:
        subprocess.run([sys.executable, *cmd, "--run", name], cwd=cfg.ROOT, check=True)
