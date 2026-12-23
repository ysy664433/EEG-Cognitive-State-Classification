"""不下载脑电和权重。检查任务、层替换、配对和第一轮复用。"""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from data.split import partitions
from experiments.ablations.protocol import MODELS, selections
from experiments.internal_ablations import features
from experiments.internal_ablations.check import check, overview, verified_counts
from experiments.internal_ablations.protocol import CONDITIONS, DATA, FOLDS, jobs
from experiments.shallow_study import run as shallow
from models import api
from models.core_shallow.model import STUDY


class InternalTests(unittest.TestCase):
    def test_schedule(self):
        plan = list(jobs())
        self.assertEqual(len({j.file for j in plan}), 430)
        self.assertEqual(len(set(plan)), len(plan))
        self.assertEqual(sum(j.condition == "base" for j in plan), 35)
        self.assertEqual(Counter(j.model for j in plan if j.condition != "base"),
                         {"shallow": 165, "eegnet": 165, "fbcsp_svm": 65})
        subset = list(jobs("fbcsp_svm", "wide_random", "r1f1", "227"))
        self.assertEqual([(j.condition, j.seed) for j in subset], [("base", 113), ("wide_random", 227)])
        with self.assertRaises(ValueError):
            list(jobs("eegnet", "no_log"))

    def test_report_and_pairing(self):
        with redirect_stdout(StringIO()):
            check()
        counts = verified_counts()
        table = overview(counts).sort_values(["model", "condition"])
        saved = pd.read_csv(DATA / "summary.csv").sort_values(["model", "condition"])
        self.assertTrue((table.people == 109).all())
        for field in ("base_ba", "ba", "delta"):
            np.testing.assert_allclose(table[field], saved[field], rtol=0, atol=1e-12)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "counts.csv"
            counts.iloc[1:, :9].to_csv(path, index=False)
            with self.assertRaises(ValueError):
                verified_counts(path)

    def test_study_can_reuse_first_round_only(self):
        folds = {f["key"]: f for f in partitions([f"S{i:03d}" for i in range(1, 110)])}
        saved = pd.DataFrame(shallow.first_repeat(folds))
        self.assertEqual(set(saved.split), set(FOLDS))
        self.assertEqual(len(saved), 109 * 3 * 5)
        self.assertEqual(set(saved.variant), set(STUDY))
        self.assertEqual((len(folds) - len(FOLDS)) * 3 * (len(STUDY) - 1), 120)
        folds["r1f1"]["outer"].pop()
        with self.assertRaises(ValueError):
            shallow.first_repeat(folds)
        with patch("sys.argv", ["run", "--mode", "fixed", "--reuse-first"]), redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as error:
                shallow.main()
            self.assertEqual(error.exception.code, 2)

    def test_shallow_aliases_use_same_network(self):
        params, _ = selections()["r1f1", MODELS["shallow"]]
        x = torch.randn(3, 64, 480)
        for code, condition in STUDY.items():
            api.seed_all(113)
            a = api.neural("shallow", 64, 480, dict(params, ablation=code))
            api.seed_all(113)
            b = api.neural("shallow", 64, 480, dict(params, ablation=condition))
            with torch.no_grad():
                torch.testing.assert_close(a.eval()(x), b.eval()(x), rtol=0, atol=0)

    def test_network_variants_and_frozen_layers(self):
        sizes = pd.read_csv(DATA / "structure.csv").set_index(["model", "condition", "split", "seed"])
        api.seed_all(113)
        x = torch.randn(2, 64, 480)
        for model in ("shallow", "eegnet"):
            params, _ = selections()["r1f1", MODELS[model]]
            for c in CONDITIONS[model]:
                with self.subTest(model=model, condition=c):
                    net = api.neural(model, 64, 480, dict(params, ablation=c))
                    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
                    self.assertEqual(trainable, sizes.loc[(model, c, "r1f1", 113), "trainable"])
                    logits = net.train()(x)
                    self.assertEqual(logits.shape, (2, 2))
                    self.assertTrue(torch.isfinite(logits).all())
                    if c.startswith("freeze"):
                        logits.sum().backward()
                        frozen = [p for p in net.parameters() if not p.requires_grad]
                        self.assertTrue(frozen and all(p.grad is None for p in frozen))

    def test_projection_directions_and_dimension_match(self):
        choices = selections()
        for fold in FOLDS:
            params, _ = choices[fold, MODELS["fbcsp_svm"]]
            def axes(condition):
                blocks = features.projectors(features.setup(params, condition), 113)
                return np.vstack([block["filters"] for block in blocks])
            w = axes("random_space")
            np.testing.assert_array_equal(w, axes("wide_random"))
            np.testing.assert_allclose(w @ w.T, np.eye(len(w)), atol=1e-12)
            base = features.setup(params, "base")
            self.assertEqual(len(w), base["components"] * len(base["bands"]))


if __name__ == "__main__":
    unittest.main()
