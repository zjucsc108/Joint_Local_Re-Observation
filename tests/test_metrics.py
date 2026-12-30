"""Small, deterministic metric tests without data files or checkpoints."""

import unittest

import torch

from jlr.metrics import Meter


class TestMetrics(unittest.TestCase):
    def test_empty_binary_ground_truth_and_strict_threshold(self):
        # A logit of zero is background. Only the first frame contributes to F.
        x = torch.tensor([1.0, -1.0, 0.0, 2.0]).view(2, 1, 1, 1, 2)
        y = torch.tensor([1, 0, 0, 0]).view_as(x)
        meter = Meter("ms3")
        meter.update(x, y, torch.ones(2, 1, dtype=torch.bool))
        score = meter.compute()
        self.assertAlmostEqual(score["J"], 75.0, places=4)
        self.assertEqual(score["F"], 100.0)

    def test_binary_pairing(self):
        # Both clips in the first pair can be thresholded perfectly in
        # isolation. Their optimal threshold intervals are disjoint.
        x = torch.tensor([3.0, 2.0, -2.0, -3.0, 3.0, -3.0, 3.0, -3.0])
        x = x.view(4, 1, 1, 1, 2)
        y = torch.tensor([1, 0]).repeat(4, 1).view_as(x)
        valid = torch.ones(4, 1, dtype=torch.bool)
        first_pair = (1.0 + 1.3 / 2.3) / 2
        expected_f = 100.0 * (first_pair + 1.0) / 2
        for bs in (1, 2, 3, 4):
            meter = Meter("s4")
            for i in range(0, 4, bs):
                s = slice(i, i + bs)
                meter.update(x[s], y[s], valid[s])
            score = meter.compute()
            self.assertAlmostEqual(score["F"], expected_f, places=4)
            self.assertAlmostEqual(score["J"], 62.5, places=4)

    def test_avss_padding_ignore_background_and_final_pair(self):
        # Six clips yield a group of four and a final pair. Each real frame
        # has background and class 70. Only the final pair mislabels class 70.
        y = torch.tensor([0, 70, 255]).repeat(6, 2, 1, 1)
        x = torch.zeros(6, 2, 71, 1, 3)
        x[:4, 0, 70, 0, 1] = 1
        x[..., 1, 0, 2] = 1
        x[:, 1] = float("nan")
        valid = torch.tensor([[True, False]] * 6)
        for bs in (1, 4):
            meter = Meter("avss")
            for i in range(0, 6, bs):
                s = slice(i, i + bs)
                meter.update(x[s], y[s], valid[s])
            score = meter.compute()
            self.assertEqual(meter.frames, 6)
            self.assertAlmostEqual(score["J"], (5 / 6 + 4 / 6) * 100 / 71, places=5)
            self.assertAlmostEqual(score["F"], (8 + 2 * 1.3 / 2.3) / 6 * 100 / 71, places=5)

    def test_reject_invalid_labels_and_scores(self):
        valid = torch.ones(1, 1, dtype=torch.bool)
        for task, channels, label in (("s4", 1, 2), ("avss", 71, 71)):
            meter = Meter(task)
            with self.assertRaises(ValueError):
                meter.update(torch.zeros(1, 1, channels, 1, 1), torch.tensor([[[[label]]]]), valid)
                meter.compute()
        meter = Meter("ms3")
        with self.assertRaises(ValueError):
            meter.update(torch.full((1, 1, 1, 1, 1), float("inf")), torch.zeros(1, 1, 1, 1), valid)
            meter.compute()


if __name__ == "__main__":
    unittest.main()
