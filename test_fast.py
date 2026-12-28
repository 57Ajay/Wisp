import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from fast import routed
from model import build_model


class ExpertTest(unittest.TestCase):
    def test_backward(self):
        torch.manual_seed(8)
        experts = build_model(tiny=True).model.layers[0].mlp.experts
        x = torch.randn(4, 32, requires_grad=True)
        weights = torch.rand(4, 2, requires_grad=True)
        probe = torch.randn_like(x)
        for ids in ([[0, 3], [2, 0], [1, 0], [3, 2]], [[2, 0]]*4):
            ids = torch.tensor(ids)
            a = experts(x, ids, weights)
            b = routed(experts, x, ids, weights)
            torch.testing.assert_close(a, b)
            inputs = [x, weights, *experts.parameters()]
            expected = torch.autograd.grad(a, inputs, probe)
            actual = torch.autograd.grad(b, inputs, probe)
            for p, q in zip(actual, expected, strict=True):
                torch.testing.assert_close(p, q)

    def test_model_loss_and_gradients(self):
        from train import forward_loss
        torch.manual_seed(31)
        reference = build_model(tiny=True)
        fast = build_model(tiny=True, fast=True)
        fast.load_state_dict(reference.state_dict())
        batch = torch.randint(3, 64, (4, 17))
        expected = forward_loss(reference, batch)
        actual = forward_loss(fast, batch)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        expected[0].backward()
        actual[0].backward()
        for p, q in zip(reference.parameters(), fast.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-6)

    def test_fast_resume(self):
        from train import tiny
        model, opt, history = tiny(12, fast=True)
        with TemporaryDirectory(dir=".") as tmp:
            root = Path(tmp)
            _, _, start = tiny(6, fast=True, save=root)
            resumed, opt2, end = tiny(12, fast=True, resume=root)
            with self.assertRaisesRegex(ValueError, "Run parameters"):
                tiny(12, fast=False, resume=root)
        self.assertEqual(start + end, history)
        torch.testing.assert_close(model.state_dict(), resumed.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(opt.state_dict(), opt2.state_dict(), rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                         "requires a BF16 CUDA GPU")
    def test_swiglu(self):
        from swiglu import SwiGLU
        torch.manual_seed(57)
        for n, w in [(0, 32), (17, 91), (4096, 3584)]:
            x = torch.randn(n, 2*w, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            g, u = x.chunk(2, dim=1)
            a = torch.nn.functional.silu(g) * u
            b = SwiGLU.apply(x)
            probe = torch.randn_like(a)
            da, = torch.autograd.grad(a, x, probe)
            db, = torch.autograd.grad(b, x, probe)
            for ref, got in [(a, b), (da, db)]:
                torch.testing.assert_close(ref, got, atol=.002, rtol=.02)
                self.assertLess(((ref.float() - got).norm() / ref.float().norm().clamp_min(1)).item(), 0.001)
