import argparse
import copy
import importlib.util
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train
from model import Config, PRESETS, PRoXAI, apply_rope, rope_tables
from training.benchmark import FixedStream
from training.kernels import configure
from training.optimizers import set_lr
from training.schedule import SequenceSchedule


def options(**kwargs):
    parser = argparse.ArgumentParser()
    train.add_training_options(parser)
    args = parser.parse_args([])
    vars(args).update(stage="pretrain", model_name="test", compact_adam=False,
                      grad_checkpoint=False, lr=0.0003, weight_decay=0.1, grad_accum=2,
                      seq_schedule=None, token_budget=None, min_lr_ratio=0.1, warmup=1,
                      keep_checkpoints=2, varlen=False)
    vars(args).update(kwargs)
    return args


def tiny():
    return Config(dim=64, hidden_dim=128, n_layers=2, n_heads=4,
                  n_kv_heads=2, vocab_size=128, max_seq_len=64, rope_theta=50000)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.device = torch.device("cpu")
        self.x = torch.randint(0, 128, (4, 16))
        self.y = torch.randint(0, 128, (4, 16))

    def test_presets(self):
        for name, cfg in PRESETS.items():
            with self.subTest(name=name), torch.device("meta"):
                model = PRoXAI(Config(**cfg))
                self.assertIs(model.lm_head.weight, model.tok_emb.weight)
                self.assertEqual(model.layers[0].attn.head_dim, 64)
                self.assertEqual(model(torch.zeros(1, 16, dtype=torch.long)).shape, (1, 32768))
                if name == "ferrum":
                    self.assertEqual(model.num_params(), 67125760)

    def test_rope(self):
        x = torch.randn(2, 4, 16, 64)
        cos, sin = rope_tables(4096, 64, 50000)
        cos, sin = cos[-16:], sin[-16:]
        expected = torch.complex(*x.chunk(2, -1)) * torch.complex(cos, sin)
        torch.testing.assert_close(apply_rope(x, cos, sin), torch.cat([expected.real, expected.imag], -1))

    def test_forward_and_gradients(self):
        self.y[0, :12] = -100
        self.y[1] = -100
        ref = PRoXAI(tiny())
        model = copy.deepcopy(ref)
        configure(model, options(stage="sft", repeat_kv=True, head_chunk=7), self.device)
        model.grad_checkpoint = True
        logits = ref.lm_head(ref._encode_hidden(self.x))
        expected = F.cross_entropy(logits.flatten(0, 1), self.y.flatten(), ignore_index=-100)
        actual = model(self.x, self.y)
        torch.testing.assert_close(actual, expected)
        expected.backward()
        actual.backward()
        for a, b in zip(ref.parameters(), model.parameters()):
            torch.testing.assert_close(a.grad, b.grad, atol=2e-6, rtol=1e-4)
        self.assertEqual(model(self.x, torch.full_like(self.y, -100)).item(), 0)
        loss, count = model.forward_loss_sum(self.x, self.y, head_chunk=9)
        self.assertEqual(count, 36)
        torch.testing.assert_close(loss / count, expected)

    def test_accumulation(self):
        ref = PRoXAI(tiny())
        model = copy.deepcopy(ref)
        args = options(loss_backend="full")
        configure(model, args, self.device)
        expected = ref(self.x, self.y)
        expected.backward()
        batches = train.BatchReplay(zip(self.x.chunk(2), self.y.chunk(2)))
        actual = train.train_step_packed(model, None, batches, args, self.device)
        torch.testing.assert_close(actual, expected)
        for a, b in zip(ref.parameters(), model.parameters()):
            torch.testing.assert_close(a.grad, b.grad, atol=2e-6, rtol=1e-4)

    def test_bf16(self):
        model = PRoXAI(tiny())
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = model(self.x, self.y)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for p in model.parameters():
            self.assertEqual(p.dtype, torch.float32)
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_static_graph(self):
        model = PRoXAI(tiny())
        configure(model, options(head_chunk=16), self.device)
        expected = model(self.x, self.y)
        expected.backward()
        grads = [p.grad.clone() for p in model.parameters()]
        model.zero_grad()
        # Dynamo graph coverage only. CUDA/Inductor is checked separately.
        compiled = torch.compile(model, backend="eager", dynamic=False, fullgraph=True)
        actual = compiled(self.x, self.y)
        actual.backward()
        torch.testing.assert_close(actual, expected)
        for param, grad in zip(model.parameters(), grads):
            torch.testing.assert_close(param.grad, grad)

    def test_variable_length_sft(self):
        model = PRoXAI(tiny())
        y = self.y.clone()
        y[0, :8] = -100
        y[1] = -100
        items = [(self.x[i:i+1], y[i:i+1], 16) for i in range(4)]
        data = argparse.Namespace(next_item=iter(items).__next__)
        args = options(stage="sft", varlen=True, batch_tokens=64)
        expected = model(self.x, y)
        expected.backward()
        gradients = [p.grad.clone() for p in model.parameters()]
        model.zero_grad()
        loss, tokens = train.train_step_varlen(model, data, args, self.device, 1, False)
        self.assertAlmostEqual(loss, expected.item(), places=5)
        self.assertEqual(tokens, 64)
        for param, grad in zip(model.parameters(), gradients):
            torch.testing.assert_close(param.grad, grad, atol=2e-6, rtol=1e-4)

    def test_training_resume_across_transition(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (np.arange(1024, dtype=np.uint16) % 128).tofile(path / "pt_a_train.bin")
            args = ["train.py", "--stage", "pretrain", "--model", "ferrum", "--data-dir", tmp,
                    "--mix", "a=1", "--optimizer", "muon", "--tokens", "256",
                    "--seq-schedule", "0:16:2:2,64:32:1:2,128:64:1:1",
                    "--warmup", "1", "--save-every", "1", "--keep-checkpoints", "4", "--out-dir", tmp]
            tokenizer = argparse.Namespace(get_vocab_size=lambda: 128)
            with patch.object(sys, "argv", args), patch.dict(PRESETS, ferrum=tiny().to_dict()), \
                    patch.object(train, "load_tokenizer", return_value=tokenizer), patch("builtins.print"):
                PRESETS["ferrum"].pop("vocab_size")
                train.main()
                exact = torch.load(path / "ckpt.pt", weights_only=True)
                (path / "ckpt.pt.2").replace(path / "ckpt.pt")
                train.main()
                resumed = torch.load(path / "ckpt.pt", weights_only=True)
            self.assertEqual(resumed["training"]["tokens"], 256)
            for name, value in exact["model"].items():
                torch.testing.assert_close(value, resumed["model"][name], rtol=0, atol=0)

    def test_optional_fallback(self):
        # assertWarns inspects every loaded module's __warningregistry__. Liger's
        # lazy __getattr__ raises ImportError there without Hugging Face transformers.
        def check_warning(recorded, prefix):
            self.assertEqual(len(recorded), 1)
            self.assertIs(recorded[0].category, UserWarning)
            message = str(recorded[0].message)
            self.assertTrue(message.startswith(prefix), message)
            self.assertTrue(message.endswith(", using PyTorch"), message)

        device = torch.device("cuda")
        actual_device = device if os.getenv("PROX_TEST_CUDA") == "1" else self.device
        reference = PRoXAI(tiny()).to(actual_device)
        x, y = self.x.to(actual_device), self.y.to(actual_device)
        y[0, :8] = -100
        expected = reference(x, y)
        expected.backward()
        for package, backend, prefix in (
            ("liger_kernel", "liger", "Liger unavailable"),
            ("cut_cross_entropy", "cce", "CCE unavailable"),
        ):
            with self.subTest(package=package):
                model = PRoXAI(tiny()).to(actual_device)
                model.load_state_dict(reference.state_dict())
                args = options(stage="sft", loss_backend=backend, fused_blocks=backend == "liger")
                # Block the root and cached children even after test_cuda_parity.
                blocked = {name: None for name in sys.modules if name.startswith(package + ".")}
                blocked[package] = None
                with patch.dict(sys.modules, blocked), warnings.catch_warnings(record=True) as recorded:
                    warnings.simplefilter("always", UserWarning)
                    configure(model, args, device)
                check_warning(recorded, prefix)
                self.assertIn(package, str(recorded[0].message))
                self.assertEqual(args.loss_backend, "chunked")
                self.assertFalse(args.fused_blocks)
                self.assertIsNone(model.fused_ce)
                self.assertIsNone(model.liger)
                self.assertIsNone(model.norm.liger)
                for layer in model.layers:
                    for module in (layer.attn, layer.ffn, layer.attn_norm, layer.ffn_norm):
                        self.assertIsNone(module.liger)
                actual = model(x, y)
                actual.backward()
                torch.testing.assert_close(actual, expected)
                for param, ref in zip(model.parameters(), reference.parameters()):
                    torch.testing.assert_close(param.grad, ref.grad)

        with patch("torch.compile", side_effect=RuntimeError("compile failed")) as compile_mock:
            with warnings.catch_warnings(record=True) as recorded:
                warnings.simplefilter("always", UserWarning)
                self.assertIs(train.compile_model(reference, options(), device), reference)
        compile_mock.assert_called_once()
        self.assertEqual(len(recorded), 1)
        self.assertIs(recorded[0].category, UserWarning)
        self.assertEqual(str(recorded[0].message), "Compile unavailable (compile failed), using eager")

    def test_optimizer_switch_and_resume(self):
        args = options()
        model, opt = train.build_model_and_optimizer(tiny(), args, self.device, None, None)

        def step(m, optimizer):
            m(self.x, self.y).backward()
            optimizer.step()
            optimizer.zero_grad()

        step(model, opt)
        legacy = {"model": model.state_dict(), "optimizer": opt.state_dict()}
        args.optimizer = "muon"
        model, opt = train.build_model_and_optimizer(tiny(), args, self.device, legacy, None)
        self.assertFalse(opt.muon.state)
        self.assertFalse(opt.adamw.state)
        self.assertEqual(len(opt.muon.param_groups[0]["params"]), 14)
        self.assertIs(opt.adamw.param_groups[0]["params"][0], model.tok_emb.weight)
        params = [p for group in opt.param_groups for p in group["params"]]
        self.assertEqual(len(set(params)), len(list(model.parameters())))
        self.assertEqual(len(set(params)), len(params))
        set_lr(opt, args, args.lr / 2)
        self.assertEqual(opt.muon.param_groups[0]["lr"], args.muon_lr / 2)
        step(model, opt)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "ckpt.pt")
            saver = train.AsyncSaver()
            saver.save_async(path, model, opt, 1, 3, args)
            step(model, opt)
            saver.wait()
            saved = torch.load(path, weights_only=True)
            self.assertEqual(saved["step"], 1)
            self.assertEqual(saved["model"]["tok_emb.weight"].data_ptr(), saved["model"]["lm_head.weight"].data_ptr())
            restored, restored_opt = train.build_model_and_optimizer(tiny(), args, self.device, saved, None)
            step(restored, restored_opt)
            for a, b in zip(model.parameters(), restored.parameters()):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            saver.save_sync(path, model, opt, 2, 3, args)
            self.assertEqual(torch.load(path + ".1", weights_only=True)["step"], 1)
            with patch("torch.save", side_effect=OSError("disk full")), self.assertRaises(OSError):
                saver.save_sync(path, model, opt, 3, 3, args)
            self.assertEqual(torch.load(path, weights_only=True)["step"], 2)

    def test_stream_and_rng(self):
        with tempfile.TemporaryDirectory() as tmp:
            parts = []
            for i, size in enumerate([256, 1024]):
                path = Path(tmp) / str(i)
                np.arange(size, dtype=np.uint16).tofile(path)
                parts.append((str(i), train.PretrainData(path, 16), 1.0))
            data = train.MixtureData(parts)
            np.testing.assert_allclose(data.probs, [0.2, 0.8])
            def stream(batch, queue):
                return train.BatchPrefetcher(FixedStream(data, 4), batch, 16,
                                              np.random.default_rng(42), self.device, queue)
            def sample(prefetch, batch):
                return torch.cat([prefetch.next()[0] for _ in range(32 // batch)])
            ref = stream(4, 0)
            expected = sample(ref, 4)
            for batch in (1, 2, 4, 8, 16, 32):
                p = stream(batch, 3)
                try:
                    torch.testing.assert_close(sample(p, batch), expected)
                finally:
                    p.close()
            p = stream(4, 8)
            try:
                p.next()
                state = train.capture_state(options(), 64, p, data, self.device)
                expected = p.next()[0]
            finally:
                p.close()
            rng = np.random.default_rng(123)
            train.restore_state(state, data, rng, self.device)
            restored = train.BatchPrefetcher(data, 4, 16, rng, self.device, 0)
            torch.testing.assert_close(restored.next()[0], expected)

    def test_schedule(self):
        schedule = SequenceSchedule("0:512:4:16,32768:1024:4:8,65536:2048:2:8,98304:4096:1:8", 1)
        self.assertEqual(schedule.steps(131072), 4)
        self.assertEqual(schedule.at(65536)[1], 2048)
        self.assertEqual(schedule.at(98304)[1], 4096)
        with self.assertRaises(ValueError):
            SequenceSchedule("0:512:4:16,32767:1024:4:8", 1)

    @unittest.skipUnless(os.getenv("PROX_TEST_CUDA") == "1", "explicit opt-in for GPU tests")
    def test_cuda_parity(self):
        device = torch.device("cuda")
        ref = PRoXAI(tiny()).to(device)
        x, y = self.x.to(device), self.y.to(device)
        y[0, :8] = -100
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = ref(x, y)
        loss.backward()
        for settings in (dict(loss_backend="full"), dict(loss_backend="liger"), dict(loss_backend="cce"), dict(fused_blocks=True),
                         dict(repeat_kv=True), dict(fullgraph=True)):
            model = PRoXAI(tiny()).to(device)
            model.load_state_dict(ref.state_dict())
            args = options(stage="sft", **settings)
            configure(model, args, device)
            if args.loss_backend != settings.get("loss_backend", "chunked") or args.fused_blocks != settings.get("fused_blocks", False):
                package = "cut_cross_entropy" if settings.get("loss_backend") == "cce" else "liger_kernel"
                self.assertIsNone(importlib.util.find_spec(package), f"Installed {package} fell back: {settings}")
                continue
            run = torch.compile(model, fullgraph=True, dynamic=False) if args.fullgraph else model
            with torch.autocast("cuda", dtype=torch.bfloat16):
                actual = run(x, y)
            actual.backward()
            torch.testing.assert_close(actual, loss, atol=0.02, rtol=0.005)
            for a, b in zip(ref.parameters(), model.parameters()):
                self.assertTrue(torch.isfinite(b.grad).all())
                torch.testing.assert_close(a.grad, b.grad, rtol=0.08, atol=0.005)


if __name__ == "__main__":
    unittest.main()
