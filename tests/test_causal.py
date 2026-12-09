"""Run from the FMLP-Rec root. Set CAUSAL_TEST_DEVICE=mps for the device checks."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from main import build_parser
from models import FMLPRecModel
from modules import CausalFilterLayer, FilterLayer
from sasrec_original import OriginalSASRecTrainer, SASRecTrainingDataset
from utils import get_dataloder


class CausalTests(unittest.TestCase):
    def setUp(self):
        self.device = os.getenv("CAUSAL_TEST_DEVICE", "cpu")
        self.args = build_parser().parse_args(["--model_name","causal_fft","--device",self.device])
        self.args.item_size = 11925
        torch.manual_seed(42)

    def test_operator_and_gradients(self):
        for n in (7, 8, 50):
            self.args.max_seq_length = n
            self.args.hidden_size = 5
            op = CausalFilterLayer(self.args).to(self.device).eval()
            cyclic = FilterLayer(self.args).to(self.device).eval()
            cyclic.load_state_dict(op.state_dict())
            x = torch.randn(3,n,5,device=self.device,requires_grad=True)
            mask = torch.ones_like(x[:,:,:1])
            mask[0,:3] = 0
            mask[2] = 0
            k = torch.fft.irfft(torch.view_as_complex(op.complex_weight[0]),n=n,dim=0)
            direct = torch.stack([((x * mask)[:,:i+1] * k[:i+1].flip([0])).sum(1) for i in range(n)],dim=1)*mask
            actual = op.filter_sequence(x,mask)
            torch.testing.assert_close(actual,direct,atol=2e-6,rtol=2e-5)
            probe = torch.randn_like(actual)
            variables = (x,op.complex_weight)
            for a,b in zip(torch.autograd.grad(actual,variables,probe),torch.autograd.grad(direct,variables,probe)):
                torch.testing.assert_close(a,b,rtol=3e-4,atol=2e-5)
                self.assertTrue(a.isfinite().all() and a.abs().max()>0)
            torch.testing.assert_close(actual[:,-1],cyclic.filter_sequence(x*mask)[:,-1],atol=2e-6,rtol=2e-5)
            changed = x.detach().clone()
            changed[:,4:] += 10
            changed[0,:3] += 20
            torch.testing.assert_close(op(x,mask)[0,3:4],op(changed,mask)[0,3:4],atol=1e-5,rtol=1e-5)
            torch.testing.assert_close(op(x,mask)[1,:4],op(changed,mask)[1,:4],atol=1e-5,rtol=1e-5)

    def test_model_and_training(self):
        model = FMLPRecModel(self.args).to(self.device).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad),839872)
        vanilla_args = build_parser().parse_args([])
        vanilla_args.item_size = self.args.item_size
        torch.manual_seed(42)
        vanilla = FMLPRecModel(vanilla_args)
        for key,value in model.state_dict().items():
            torch.testing.assert_close(value.cpu(),vanilla.state_dict()[key],rtol=0,atol=0)
        histories = [[2,3,4,5,6,7,8],[9,10,11,12,13,14]]
        seq = {"user_seq":histories,"sample_seq":[[20,21],[25,26]]}
        train,valid,test = get_dataloder(self.args,seq)
        self.assertIsInstance(train.dataset,SASRecTrainingDataset)
        self.assertTrue(train.sampler.replacement)
        index,ids,pos,neg = train.dataset[0]
        self.assertEqual(ids[ids>0].tolist(),[2,3,4,5])
        self.assertEqual(pos[pos>0].tolist(),[3,4,5,6])
        self.assertFalse(set(neg[neg>0].tolist()) & set(histories[0][:-2]))
        ids,pos,neg = [v.to(self.device)[None] for v in (ids,pos,neg)]
        changed = ids.clone()
        changed[:,-2:] = 17
        with patch.object(model,"_sasrec_attention_mask",side_effect=AssertionError):
            a,b = model(ids),model(changed)
        torch.testing.assert_close(a[:,:-2],b[:,:-2],rtol=1e-4,atol=1e-5)
        for outputs in (a,b):
            self.assertTrue(torch.isfinite(outputs).all())
            self.assertEqual(outputs[ids==0].count_nonzero().item(),0)
        items=model.item_embeddings.weight.T
        torch.testing.assert_close(a[:,:-2]@items,b[:,:-2]@items,rtol=1e-4,atol=1e-5)
        with torch.no_grad():
            model.item_embeddings.weight[0].add_(100)
        torch.testing.assert_close(a,model(ids),rtol=1e-5,atol=1e-5)
        with tempfile.TemporaryDirectory() as tmp:
            self.args.log_file=str(Path(tmp)/"train.log")
            trainer=OriginalSASRecTrainer(model,train,valid,test,self.args)
            noisy = a.detach().clone()
            noisy[pos==0] = 10
            torch.testing.assert_close(trainer.cross_entropy(a,pos,neg),trainer.cross_entropy(noisy,pos,neg))
            trainer.train(0)
            for layer in model.item_encoder.layer:
                grad=layer.filterlayer.complex_weight.grad
                self.assertTrue(grad.isfinite().all() and grad.abs().sum()>0)
            model.eval()
            expected=model(ids).detach().clone()
            path=Path(tmp)/"smoke.pt"
            torch.save(model.state_dict(),path)
            with torch.no_grad():
                model.position_embeddings.weight.zero_()
            trainer.load(path)
            torch.testing.assert_close(expected,model(ids))
