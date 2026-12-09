import os
import unittest

import torch

from datasets import FMLPRecDataset
from main import build_parser
from models import FMLPRecModel, prefix_alpha


class DriftTest(unittest.TestCase):
    def setUp(self):
        self.device = os.environ.get("DRIFT_TEST_DEVICE", "cpu")

    def test_seed_equivalence_and_gradients(self):
        args = build_parser().parse_args([])
        args.item_size = 11925
        torch.manual_seed(42)
        base = FMLPRecModel(args).to(self.device).eval()
        drift_args = build_parser().parse_args(["--model_name", "drift_adaptive"])
        drift_args.item_size = args.item_size
        torch.manual_seed(42)
        drift = FMLPRecModel(drift_args).to(self.device).eval()
        self.assertEqual(sum(p.numel() for p in drift.parameters() if p.requires_grad), 839924)
        self.assertEqual(sum(p.numel() for p in base.parameters()), 839872)
        for key, weight in base.state_dict().items():
            self.assertTrue(torch.equal(weight, drift.state_dict()[key]))
        ids = torch.tensor([[0]*47 + [2,2,2], [0]*46 + [1,2,3,4], [0]*50], device=self.device)
        alpha = prefix_alpha(ids, drift.item_embeddings(ids))
        self.assertFalse(alpha.requires_grad)
        x = torch.randn(3, 50, 64, device=self.device)
        for left, right in zip(base.item_encoder.layer, drift.item_encoder.layer):
            torch.testing.assert_close(left.filterlayer(x), right.filterlayer(x, alpha))
        result = drift(ids)
        torch.testing.assert_close(base(ids), result)
        (result * torch.randn_like(result)).sum().backward()
        for block in drift.item_encoder.layer:
            grad = block.filterlayer.q.grad
            self.assertTrue(grad.isfinite().all() and grad.abs().sum() > 0)
        self.assertTrue(all(p.grad.isfinite().all() for p in drift.parameters()))
        self.assertGreater(drift.item_embeddings.weight.grad.abs().sum().item(), 0)

    def test_short_prefixes_and_target_exclusion(self):
        args = build_parser().parse_args(["--max_seq_length","4"])
        args.item_size = 8
        table = torch.tensor([[3., 9.], [1.,0.], [-1.,0.], [0.,1.]], device=self.device)
        ids = torch.tensor([[0,0,0,0],[0,0,0,2],[0,0,1,1],[0,0,1,2],[0,1,2,3]],device=self.device)
        torch.testing.assert_close(prefix_alpha(ids, table[ids]).flatten(),
                                   torch.tensor([.5,.5,0.,1.,.75],device=self.device))
        for split, offset in (("train",-3),("valid",-2),("test",-1)):
            a = [1,2,1,2,1,2]
            b = a.copy()
            b[offset] = 3
            first, second = [FMLPRecDataset(args,[row],data_type=split)[-1] for row in (a,b)]
            self.assertNotEqual(first[2].item(),second[2].item())
            self.assertTrue(torch.equal(first[1],second[1]))
            prefix = torch.stack([first[1],second[1]]).to(self.device)
            alphas = prefix_alpha(prefix, table[prefix])
            torch.testing.assert_close(alphas[0],alphas[1])


if __name__ == "__main__":
    unittest.main()
