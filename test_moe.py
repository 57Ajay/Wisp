"""Small offline checks. Start with RoutingTest to see what top-2 means."""
import unittest

import torch


class RoutingTest(unittest.TestCase):
    def test_top_two(self):
        logits = torch.log(torch.tensor([
            [0.10, 0.50, 0.30, 0.10],
            [0.60, 0.10, 0.10, 0.20],
            [0.25, 0.10, 0.50, 0.15],
            [0.10, 0.20, 0.05, 0.65],
        ]))
        scores = logits.softmax(dim=-1)
        selected, ids = scores.topk(2, dim=-1)
        weights = selected / selected.sum(dim=-1, keepdim=True)
        print("\nRouter probabilities:", scores, "\nExperts:", ids, "\nWeights:", weights)

        experts = [lambda x: x, lambda x: 2*x, lambda x: 6*x, lambda x: x+1]
        tokens = torch.tensor([2., 3., 4., 5.])
        outputs = []
        for token, pair, mix in zip(tokens, ids, weights):
            values = torch.stack([experts[i](token) for i in pair])
            outputs.append(mix @ values)

        self.assertEqual(ids.tolist(), [[1, 2], [0, 3], [2, 0], [3, 1]])
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones(4))
        print("Token 0: 0.625 * (2 * 2) + 0.375 * (6 * 2) =", outputs[0].item())
        torch.testing.assert_close(torch.stack(outputs), torch.tensor([7., 3.25, 52/3, 118/17]))


class ModelTest(unittest.TestCase):
    def test_full_config(self):
        from model import build_model, parameter_counts
        with torch.device("meta"):
            model = build_model()
        counts = parameter_counts(model)
        print("Unique, active:", counts)
        self.assertEqual(counts, (1_484_948_480, 427_983_872))
        self.assertEqual(model.config._attn_implementation, "sdpa")
        self.assertEqual(model.config._experts_implementation, "eager")

    def test_forward_and_gradients(self):
        from model import build_model
        torch.set_num_threads(1)
        torch.manual_seed(7)
        model = build_model(tiny=True)
        layer = model.model.layers[0]
        self.assertEqual(model.lm_head.weight.data_ptr(), model.model.embed_tokens.weight.data_ptr())
        def show(module, inputs, output):
            tensors = output if isinstance(output, tuple) else (output,)
            print(type(module).__name__, [tuple(t.shape) for t in tensors if torch.is_tensor(t)])

        hooks = [module.register_forward_hook(show) for module in (
            model.model.embed_tokens, layer.input_layernorm, model.model.rotary_emb,
            layer.self_attn, layer.mlp.gate, layer.mlp.experts, model.lm_head)]
        x = torch.tensor([[1, 4, 5, 6, 7, 8, 9, 2]])
        out = model(x)
        for hook in hooks:
            hook.remove()
        self.assertEqual(out.logits.shape, (1, 8, 64))
        self.assertEqual(out.router_logits[0].shape, (8, 4))
        self.assertTrue(out.aux_loss.requires_grad)
        aux_grad, = torch.autograd.grad(out.aux_loss, layer.mlp.gate.weight, retain_graph=True)
        self.assertGreater(aux_grad.norm().item(), 0)
        out.logits.float().square().mean().backward()
        for p in (layer.mlp.gate.weight, layer.mlp.experts.down_proj):
            self.assertGreater(p.grad.norm().item(), 0)
        x[:, 5:] = 33
        with torch.no_grad():
            torch.testing.assert_close(model(x).logits[:, :5], out.logits[:, :5])


class PipelineTest(unittest.TestCase):
    def test_opposite_layer_imbalances(self):
        from train import layer_balance
        from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func
        a = torch.tensor([[3., 2., 0., 0.]] * 4, requires_grad=True)
        logits = (a, a.flip(-1))
        aux, shares = layer_balance(logits, 2)
        pooled = load_balancing_loss_func(logits, 4, 2)
        self.assertGreater(aux.item(), pooled.item())
        self.assertEqual(shares.tolist(), [[0.5, 0.5, 0., 0.], [0., 0., 0.5, 0.5]])
        aux.backward()
        self.assertGreater(a.grad.norm().item(), 0)

    def test_pilot_warmup_and_routing_guard(self):
        from train import PILOT_SCHEDULE, PILOT_STEPS, learning_rate, router_health
        self.assertEqual(PILOT_STEPS, 22)
        self.assertAlmostEqual(learning_rate(1, PILOT_SCHEDULE), 6e-7)
        self.assertLess(learning_rate(PILOT_STEPS, PILOT_SCHEDULE), 3e-4)
        healthy = [0.125] * 8
        stuck = [0.49, 0.49] + [0.02 / 6] * 6
        result = router_health([healthy, stuck], 4)
        self.assertEqual(result["unhealthy_steps"], 5)
        self.assertAlmostEqual(result["worst_pair"], 0.98)
        self.assertEqual(router_health([healthy], 4)["unhealthy_steps"], 0)
        dead = router_health([[0.25] * 4 + [0.] * 4], 0)
        self.assertEqual(dead["dead_slots"], 4)
        self.assertEqual(dead["unhealthy_steps"], 1)
        with self.assertRaises(ValueError):
            router_health([[float("nan")] * 8], 0)

    def test_tokenizer_and_mixture(self):
        from prepare import document_id, excluded, fit_tokenizer, mix_order, SPECIAL, windows
        from collections import Counter
        tok = fit_tokenizer(["some synthetic words"] * 5, 280)
        sample = "नमस्ते\n\tfoo() 😀" + SPECIAL[-1]
        self.assertEqual(tok.decode(tok.encode(sample)), sample)
        self.assertEqual(tok.convert_tokens_to_ids(SPECIAL), list(range(7)))
        self.assertEqual(document_id("Å   b"), document_id("a\u030a\nb"))
        self.assertIsNotNone(excluded("spam " * 250))
        self.assertEqual(list(windows(range(7), 3)), [[0, 1, 2, 3], [3, 4, 5, 6]])
        self.assertEqual(mix_order(1), mix_order(1))
        self.assertNotEqual(mix_order(1), mix_order(2))
        self.assertEqual(sorted(Counter(mix_order(1)).values()), [1600, 4000, 10400])

    def test_parallel_screening_preserves_order(self):
        from collections import Counter
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch
        from prepare import documents

        raw = [f"Document {i} describes how water evaporates from a lake and "
               "returns to the ground when rain falls from clouds." for i in range(1025)]
        raw.extend(["", raw[0].upper(), raw[-1]])

        def collect(pool):
            counts = Counter()
            with patch("prepare.rows", return_value=iter(raw)):
                result = list(documents("test", set(), counts, pool))
            return result, counts

        expected = collect(None)
        self.assertEqual(len(expected[0]), 1025)
        self.assertEqual(expected[1]["length"], 1)
        self.assertEqual(expected[1]["duplicate"], 2)
        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(collect(pool), expected)

    def test_shift_loss_and_lr(self):
        from train import forward_loss, learning_rate, split_targets
        from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func
        from model import build_model
        batch = torch.tensor([[11, 25, 48, 17]])
        x, y = split_targets(batch)
        self.assertEqual(x.tolist(), [[11, 25, 48]])
        self.assertEqual(y.tolist(), [[25, 48, 17]])
        model = build_model(tiny=True)
        loss, ce, aux, load = forward_loss(model, batch)
        ref = model(x)
        expected = torch.nn.functional.cross_entropy(ref.logits[0], y[0])
        torch.testing.assert_close(ce, expected)
        per_layer = [load_balancing_loss_func((x,), 4, 2) for x in ref.router_logits]
        torch.testing.assert_close(aux, torch.stack(per_layer).mean())
        torch.testing.assert_close(loss, expected + 0.001 * aux)
        torch.testing.assert_close(load.sum(-1), torch.ones(2))
        self.assertAlmostEqual(learning_rate(1, 100), 1.5e-4)
        self.assertAlmostEqual(learning_rate(85, 100), 3e-4)
        self.assertAlmostEqual(learning_rate(100, 100), 3e-5)
        self.assertAlmostEqual(learning_rate(1, 76294), 6e-7)
        self.assertEqual(learning_rate(500, 76294), 3e-4)
        self.assertEqual(learning_rate(64849, 76294), 3e-4)
        self.assertLess(learning_rate(64850, 76294), 3e-4)
        self.assertAlmostEqual(learning_rate(76294, 76294), 3e-5)

    def test_validation_weights_and_limit(self):
        import numpy as np
        from model import build_model
        from train import validation
        model = build_model(tiny=True)
        valid = {"a": np.ones((3, 17), dtype="<u2"), "b": np.full((2, 17), 7, dtype="<u2")}
        full = validation(model, valid, 2)
        short = validation(model, valid, 2, limit=1)
        self.assertEqual(full["targets"], 5 * 16)
        self.assertEqual(short["targets"], 2 * 16)
        losses = full["by_source"]
        self.assertAlmostEqual(full["ce"], (3 * losses["a"] + 2 * losses["b"]) / 5)

    def test_resume(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from train import tiny
        from checkpoint import latest
        whole, full_opt, history = tiny(12)
        with TemporaryDirectory(dir=".") as tmp:
            root = Path(tmp)
            _, _, first = tiny(6, save=root)
            good = latest(root)
            broken = root / "step-000000007"
            broken.mkdir()
            (broken / "state.pt").write_bytes(b"truncated")
            (broken / "complete.json").write_bytes((good / "complete.json").read_bytes())
            self.assertEqual(latest(root), good)
            resumed, opt, rest = tiny(12, resume=root)
            with self.assertRaisesRegex(ValueError, "Run parameters"):
                tiny(12, resume=root, seed=999)
        self.assertEqual(first + rest, history)
        self.assertLess(history[-1]["ce"], history[0]["ce"] / 2)
        torch.testing.assert_close(whole.state_dict(), resumed.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(full_opt.state_dict(), opt.state_dict(), rtol=0, atol=0)


class ExportTest(unittest.TestCase):
    def test_inference_dtype(self):
        from unittest.mock import patch
        from generate import inference_dtype

        with patch("torch.cuda.is_bf16_supported", return_value=False) as supported:
            self.assertEqual(inference_dtype("cpu"), torch.float32)
            supported.assert_not_called()
            self.assertEqual(inference_dtype("cuda"), torch.float16)
            supported.assert_called_once_with(including_emulation=False)
            supported.return_value = True
            self.assertEqual(inference_dtype("cuda"), torch.bfloat16)

    def test_expression_checks(self):
        from python_eval import cases, score
        self.assertEqual(len(set(cases())), 100)
        self.assertEqual(score(" (x + 1)", "x+1"), (1, 1))
        self.assertEqual(score("1 + x", "x+1"), (1, 0))
        self.assertEqual(score("1 / 0", "x+1"), (1, 0))
        self.assertEqual(score("x +", "x+1"), (0, 0))

    def test_inference_round_trip(self):
        import json
        from generate import complete, load_model
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from export import save_export
        from model import build_model
        vocab = ["<pad>", "<bos>", "<eos>", "<unk>", "Water", "turns", "into", "vapor"]
        vocab.extend(str(i) for i in range(8, 64))
        backend = Tokenizer(models.WordLevel(dict(zip(vocab, range(64))), unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>",
                                      bos_token="<bos>", eos_token="<eos>", unk_token="<unk>")
        torch.set_num_threads(1)
        torch.manual_seed(57)
        with TemporaryDirectory(dir=".") as tmp:
            dst = Path(tmp) / "export"
            model = build_model(tiny=True, tokenizer=tok)
            freqs = model.model.rotary_emb.inv_freq.clone()
            save_export(model, tok, dst)
            torch.testing.assert_close(model.model.rotary_emb.inv_freq, freqs, rtol=0, atol=0)
            self.assertTrue(all(p.dtype == torch.bfloat16 for p in model.parameters()))
            self.assertTrue((dst / "checksums.json").exists())

            loaded, tokenizer = load_model(dst, "cpu")
            ref = json.loads((dst / "reference.json").read_text())
            expected = ref["generated"][0][len(ref["ids"][0]):]
            self.assertEqual(complete(loaded, tokenizer, "Water turns into vapor", 6),
                             tok.decode(expected, skip_special_tokens=True))
            with self.assertRaisesRegex(ValueError, "context"):
                complete(loaded, tokenizer, "Water", loaded.config.max_position_embeddings)
            with self.assertRaisesRegex(ValueError, "nonempty"):
                complete(loaded, tokenizer, "", 6)
            with self.assertRaisesRegex(ValueError, "positive"):
                complete(loaded, tokenizer, "Water", 0)
