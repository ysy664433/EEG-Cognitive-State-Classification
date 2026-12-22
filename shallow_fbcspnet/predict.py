"""预测接口。传入与公共预处理相同的 EEG，支持单段或批量。"""
import argparse
from pathlib import Path
import numpy as np
import torch
import config as cfg
from model import build
from dataset import check_x


class Predictor:
    def __init__(self, checkpoint, device="cpu"):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.info = saved["info"]
        self.model, _ = build(self.info["model"], self.info["backend"])
        self.model.load_state_dict(saved["state"])
        self.device = device
        self.model.to(device).eval()

    @torch.inference_mode()
    def predict(self, x):
        x = np.asarray(x)
        x = check_x(x[None] if x.ndim == 2 else x, self.info["model"])
        batches = torch.from_numpy(x).split(self.info["train"]["batch_size"])
        probs = torch.cat([self.model(b.to(self.device)).softmax(1).cpu() for b in batches])
        return probs.argmax(1).numpy(), probs.numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--run", default="baseline")
    parser.add_argument("--checkpoint", type=Path, help="Explicit path to best.pth or refit.pth")
    args = parser.parse_args()
    predictor = Predictor(args.checkpoint or cfg.OUTPUT / args.run / "best.pth")
    labels, probs = predictor.predict(np.load(args.file, allow_pickle=False))
    for label, p in zip(labels, probs):
        print(predictor.info["labels"][label], p.tolist())
