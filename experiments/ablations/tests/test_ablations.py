"""用仓库内的实验设计表和构造信号检查协议，无需 EEG 数据或权重包。"""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mne
import numpy as np

from experiments.ablations.metrics import paired_scores, recalls, summarize
from experiments.ablations.protocol import (
    FOLDS, MODELS, STUDIES, comparisons, jobs, rows, selections,
)
from experiments.ablations.signals import first_round, record_trials, remove_band


class ProtocolTests(unittest.TestCase):
    def test_folds_are_first_repeat_and_subject_disjoint(self):
        people = [f"S{i:03d}" for i in range(1, 110)]
        folds = first_round(people)
        self.assertEqual(tuple(folds), FOLDS)
        self.assertCountEqual([p for f in folds.values() for p in f["outer"]], people)
        for fold in folds.values():
            self.assertFalse(set(fold["pool"]) & set(fold["outer"]))

    def test_every_new_fit_matches_the_weight_index(self):
        choices = selections()
        plan = list(jobs(STUDIES, "core", "all", "all", choices))
        self.assertEqual(Counter(j.study for j in plan), {"main": 35, "windows": 140, "electrodes": 114})
        actual = [(j.study, MODELS[j.model], j.condition, j.split, j.seed, j.config(choices)[1])
                  for j in plan if j.study != "main"]
        published = [(r["experiment"], r["model"], r["condition"], r["split"], int(r["seed"]),
                      int(r["epochs"]) if r["epochs"] else None) for r in rows("weights.csv")]
        self.assertCountEqual(actual, published)
        for j in plan:
            if j.model == "fbcsp_svm" and (j.condition == "central3" or j.condition.endswith("_c2")):
                self.assertEqual(j.config(choices)[0]["components"], 2)
        self.assertEqual(choices["r1f2", "FBCSP_SVM"][0]["components"], 4)

    def test_bands_reuse_base_and_comparison_direction_matches_report(self):
        plan = list(jobs(("bands",), "core", "all", "all", selections()))
        self.assertEqual(len(plan), 35)
        self.assertTrue(all(j.condition == "base" for j in plan))
        actual = [(label, *pair) for model, label in MODELS.items()
                  for pair in comparisons(STUDIES, model)]
        expected = [(r["model"], r["test"], r["baseline"], r["condition"]) for r in rows("overview.csv")]
        self.assertEqual(len(actual), 33)
        self.assertCountEqual(actual, expected)

    def test_invalid_seed_and_missing_replay_are_rejected(self):
        from experiments.ablations.train import weight_sources

        with self.assertRaisesRegex(ValueError, "113"):
            list(jobs(("windows",), "fbcsp_svm", "r1f1", "227", selections()))
        plan = list(jobs(("windows",), "shallow", "r1f1", "113", selections()))
        with TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            weight_sources(plan[1:], replay=Path(tmp))


class SignalTests(unittest.TestCase):
    def test_precue_cannot_see_signal_after_onset(self):
        for rate in (128, 160):
            with self.subTest(rate=rate):
                x = np.zeros((2, 7 * rate))
                x[:, 2 * rate:] = 1e-6 * np.sin(2 * np.pi * 10 * np.arange(5 * rate) / rate)
                info = mne.create_info(["C3.", "C4."], rate, ch_types="eeg")
                raw = mne.io.RawArray(x, info, verbose="ERROR")
                raw.set_annotations(mne.Annotations([2], [4], ["T1"]))
                with patch("mne.io.read_raw_edf", return_value=raw):
                    trial, label, waves = next(record_trials(Path("S001R04.edf"), ["C3", "C4"]))
                self.assertEqual((trial, label), ("S001_R04_E000", 0))
                self.assertEqual(waves["base"].shape, (2, 480))
                self.assertEqual(waves["pre"].shape, (2, 160))
                np.testing.assert_array_equal(waves["pre"], 0)
                self.assertGreater(np.max(np.abs(waves["early"])), 0.5)
                np.testing.assert_array_equal(waves["base"][:, 160:], waves["t1_4"][:, :320])

    def test_band_is_half_open_and_does_not_mutate_input(self):
        time = np.arange(480) / 160
        keep = np.cos(2 * np.pi * 13 * time)
        signal = (keep + np.sin(2 * np.pi * 8 * time)).astype(np.float32)[None, None, :]
        original = signal.copy()
        masked = remove_band(signal, 8, 13)
        np.testing.assert_array_equal(signal, original)
        np.testing.assert_allclose(masked[0, 0], keep, atol=1e-6)


class ScoringTests(unittest.TestCase):
    def test_unpaired_training_seeds_are_rejected(self):
        scores = {("shallow", "base", "r1f1", "S004"): {113: [0.8, 0.7]},
                  ("shallow", "t1_4", "r1f1", "S004"): {227: [0.6, 0.6]}}
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "训练种子"):
            summarize(scores, ("windows",), Path(tmp))

    def test_balanced_accuracy_and_equal_weight_per_person(self):
        # 三次左手都对、一次右手错，普通准确率 75%，BA 为 50%。
        sides = recalls(np.array([0, 0, 0, 1]), np.zeros(4, dtype=int))
        self.assertEqual(sides.mean(), 0.5)
        baseline = np.full((3, 2), 0.5)
        current = np.array([[1, 1], [0.5, 0.5], [0, 0]])
        stats, parts = paired_scores(baseline, current, np.array(["a", "a", "b"]))
        self.assertEqual(stats["mean"], 0)
        self.assertEqual(stats["folds_down"], 1)
        self.assertEqual([p["people"] for p in parts], [2, 1])


if __name__ == "__main__":
    unittest.main()
