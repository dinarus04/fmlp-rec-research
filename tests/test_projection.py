import unittest
import torch

from datasets import FMLPRecDataset
from main import build_parser
from models import FMLPRecModel


class ProjectionTest(unittest.TestCase):
    def test_identity_halves_reproduce_addition(self):
        dates = [[0, 0, 3 * 86400, 50 * 86400]]
        variants = []
        for mode in ("gap", "gap_concat"):
            args = build_parser().parse_args(["--time_mode", mode])
            args.item_size = 8
            torch.manual_seed(42)
            model = FMLPRecModel(args).eval()
            data = FMLPRecDataset(args, [[1, 2, 3, 4]], data_type="test", timestamps=dates)
            _, items, _, _, gaps = data[0]
            variants.append((model, items[None], gaps[None]))
        add, ids, gaps = variants[0]
        concat, other_ids, other_gaps = variants[1]
        self.assertTrue(torch.equal(ids, other_ids) and torch.equal(gaps, other_gaps))
        layer = concat.gap_projection
        self.assertEqual(tuple(layer.weight.shape), (64, 128))
        eye = torch.eye(64)
        with torch.no_grad():
            layer.weight.copy_(torch.cat((eye, eye), dim=1))
            layer.bias.zero_()
        torch.testing.assert_close(concat(ids, gaps), add(ids, gaps))
        concat(ids, gaps)[:, -1, 0].sum().backward()
        self.assertGreater(layer.weight.grad[:, 64:].abs().sum().item(), 0)
