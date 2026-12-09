import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from datasets import FMLPRecDataset
from models import FMLPRecModel, normalized_decay


class DecayTest(unittest.TestCase):
    def config(self, mode):
        return SimpleNamespace(time_mode=mode, decay_half_life_days=30, max_seq_length=5,
                               item_size=30, hidden_size=4, hidden_dropout_prob=0, num_hidden_layers=1,
                               hidden_act="gelu", no_filters=False, initializer_range=.02)

    def test_padding_and_rms(self):
        items = torch.tensor([[0, 0, 3, 4], [0, 0, 0, 0], [0, 1, 2, 3]])
        ages = torch.tensor([[0., 0., 30., 0.], [0.] * 4, [0.] * 4])
        weights = normalized_decay(items, ages, 30)
        torch.testing.assert_close(weights[0, 2:].square().mean(), torch.tensor(1.))
        torch.testing.assert_close(weights[0, 2] * 2, weights[0, 3])
        torch.testing.assert_close(weights[items == 0], torch.ones_like(weights[items == 0]))
        torch.testing.assert_close(weights[2], torch.ones(4))

    def test_weights_reach_filter_and_exclude_target(self):
        for mode in ("none", "gap"):
            config = self.config(mode)
            model = FMLPRecModel(config).eval()
            dates = [0, 30, 60]
            for target_date in (61, 999):
                ds = FMLPRecDataset(config, [[1, 2, 3, 4]], data_type="test",
                                    timestamps=[[d * 86400 for d in dates + [target_date]]])
                _, ids, _, _, *features = (t.unsqueeze(0) for t in ds[0])
                torch.testing.assert_close(features[-1], torch.tensor([[0., 0., 60., 30., 0.]]))
                with torch.no_grad(), patch.object(model.item_encoder, "forward", wraps=model.item_encoder.forward) as call:
                    model(ids, *features)
                    original = model.add_position_embedding(ids, features[0] if mode == "gap" else None)
                    expected = original * normalized_decay(ids, features[-1], 30).unsqueeze(-1)
                    torch.testing.assert_close(call.call_args.args[0], expected)
