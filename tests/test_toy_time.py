import unittest
from types import SimpleNamespace

import torch

from datasets import FMLPRecDataset
from models import FMLPRecModel


class TimeFeaturesTest(unittest.TestCase):
    def make_dataset(self, mode, days, split="test"):
        args = SimpleNamespace(max_seq_length=5, time_mode=mode, grid_days=7, item_size=100)
        items = [list(range(1, len(days) + 1))]
        return FMLPRecDataset(args, items, data_type=split, timestamps=[[d * 86400 for d in days]])

    def test_gap_excludes_target(self):
        for target in [17, 1000]:
            features = self.make_dataset("gap", [0, 0, 3, 10, target])[0][-1]
            self.assertEqual(features.tolist(), [0, 1, 2, 4, 5])

    def test_grid_excludes_target(self):
        for target in [28, 700]:
            features = self.make_dataset("grid", [7, 7, 21, target])[0][-1]
            self.assertEqual(features.tolist(), [0, 0, 3, 3, 5])

    def test_splits_share_targets_and_cold_start(self):
        for mode in ["gap", "grid"]:
            days = [0, 1, 2, 3, 4, 5]
            training = self.make_dataset(mode, days, "train")
            self.assertEqual([x[2].item() for x in training], [1, 2, 3, 4])
            self.assertEqual(training[0][-1].tolist(), [0] * 5)
            self.assertEqual(self.make_dataset(mode, days, "valid")[0][2].item(), 5)
            self.assertEqual(self.make_dataset(mode, days)[0][2].item(), 6)

    def test_grid_pooling(self):
        args = SimpleNamespace(item_size=20, hidden_size=2, max_seq_length=5,
                               hidden_dropout_prob=0, num_hidden_layers=1,
                               hidden_act="gelu", no_filters=False, initializer_range=.02)
        model = FMLPRecModel(args)
        with torch.no_grad():
            model.item_embeddings.weight[0].fill_(9)
        events = torch.tensor([[[0., 0.], [0., 0.], [2., 4.], [4., 6.], [5., 8.]]])
        def result(slots):
            return model.pool_calendar_bins(events, torch.tensor([slots]))[0].tolist()
        self.assertEqual(result([0, 0, 3, 3, 5]), [[9, 9], [9, 9], [3, 5], [0, 0], [5, 8]])
        self.assertEqual(result([0, 0, -1, -1, 5]), [[0, 0]] * 4 + [[5, 8]])
        self.assertEqual(result([0, 0, 0, 0, 0]), [[9, 9]] * 5)


if __name__ == "__main__":
    unittest.main()
