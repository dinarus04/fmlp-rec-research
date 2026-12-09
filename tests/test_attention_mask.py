import unittest
from unittest.mock import patch

import torch

from main import build_parser
from models import FMLPRecModel


class AttentionMaskTest(unittest.TestCase):
    def make_model(self, *flags):
        args = build_parser().parse_args(["--max_seq_length", "4", *flags])
        args.item_size = 12
        return FMLPRecModel(args)

    def test_fft_skips_mask_construction(self):
        ids = torch.tensor([[0, 0, 3, 5]])
        for mode, features in [("none", None), ("gap", torch.tensor([[0, 0, 1, 2]])),
                               ("grid", torch.tensor([[0, 0, 2, 4]]))]:
            with self.subTest(mode=mode):
                model = self.make_model("--time_mode", mode)
                with patch.object(model, "_sasrec_attention_mask", side_effect=AssertionError):
                    model(ids, features)[:, -1, 0].sum().backward()

    def test_sasrec_receives_causal_and_padding_mask(self):
        model = self.make_model("--no_filters")
        ids = torch.tensor([[0, 3, 5, 0], [1, 2, 3, 4]])
        received = []
        model.item_encoder.layer[0].attention.register_forward_pre_hook(
            lambda module, args: received.append(args[1]))
        model(ids)
        allowed = torch.tensor([[[item != 0 and key <= query for key, item in enumerate(row)]
                                 for query in range(len(row))] for row in ids.tolist()])
        expected = (~allowed).float().unsqueeze(1) * -10000
        torch.testing.assert_close(received[0], expected, rtol=0, atol=0)
