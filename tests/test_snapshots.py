import argparse
import errno
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import chat
import train


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.snapshots = self.root / "snapshots"
        self.ckpt = self.root / "ckpt.pt"
        (np.arange(512, dtype=np.uint16) % 128).tofile(self.root / "pt_a_train.bin")

    def archive(self, step):
        return self.snapshots / f"step_{step:08d}.pt"

    def run_training(self, *flags):
        argv = [
            "train.py", "--stage", "pretrain", "--model", "ferrum", "--data-dir", str(self.root),
            "--out-dir", str(self.root), "--mix", "a=1", "--steps", "7", "--seq-len", "16",
            "--micro-batch", "1", "--grad-accum", "1", "--save-every", "2",
            "--keep-checkpoints", "2", "--warmup", "1", "--prefetch", "2", *flags,
        ]
        preset = dict(dim=32, hidden_dim=64, n_layers=1, n_heads=4, n_kv_heads=2)
        tokenizer = argparse.Namespace(get_vocab_size=lambda: 128)
        with patch.object(sys, "argv", argv), patch.dict(train.PRESETS, ferrum=preset), \
                patch.object(train, "load_tokenizer", return_value=tokenizer), \
                patch("torch.cuda.is_available", return_value=False), patch("builtins.print"):
            train.main()

    def test_schedule_rotation_and_resume(self):
        flags = ("--snapshot-steps", "1, 3, 4, 4, 7", "--snapshot-every", "3")
        self.run_training(*flags)
        self.assertEqual(set(self.snapshots.iterdir()), {self.archive(i) for i in (1, 3, 4, 6, 7)})
        self.assertEqual(torch.load(self.ckpt, weights_only=True)["step"], 7)
        self.assertTrue(self.archive(7).samefile(self.ckpt))
        previous = self.root / "ckpt.pt.1"
        self.assertTrue(self.archive(6).samefile(previous))
        self.assertFalse((self.root / "ckpt.pt.2").exists())
        self.assertEqual(torch.load(self.archive(4), weights_only=True)["step"], 4)
        original = {p: (p.stat().st_ino, p.read_bytes()) for p in self.snapshots.iterdir()}
        # Resume from an earlier rolling checkpoint and encounter the same snapshots again.
        os.replace(previous, self.ckpt)
        self.run_training(*flags)
        for path, (inode, content) in original.items():
            self.assertEqual(path.stat().st_ino, inode)
            self.assertEqual(path.read_bytes(), content)
        self.assertEqual(torch.load(self.ckpt, weights_only=True)["step"], 7)

    def test_weights_only_and_chat(self):
        self.run_training("--sync-save", "--snapshot-steps", "1,2", "--snapshot-weights-only")
        self.assertEqual(set(self.snapshots.iterdir()), {self.archive(i) for i in (1, 2, 7)})
        for step in (1, 2, 7):
            payload = torch.load(self.archive(step), weights_only=True, mmap=True)
            self.assertEqual(set(payload), {"model", "config", "step", "stage", "model_name"})
            self.assertEqual(payload["step"], step)
        rolling = torch.load(self.ckpt, weights_only=True)
        self.assertTrue(rolling["optimizer"]["state"])
        self.assertTrue(rolling["training"])
        for key, value in rolling["model"].items():
            torch.testing.assert_close(payload["model"][key], value)
        tokenizer = argparse.Namespace(encode=lambda text: argparse.Namespace(ids=[1]), decode=lambda ids: "x")
        argv = ["chat.py", "--cpu", "--ckpt", str(self.archive(2)), "--prompt", "test", "--max-new-tokens", "1"]
        with patch.object(sys, "argv", argv), patch.object(chat, "load_tokenizer", return_value=tokenizer), \
                patch("sys.stdout", new_callable=io.StringIO) as stdout:
            chat.main()
            self.assertIn("text completion mode", stdout.getvalue())

    def test_final_only_and_single_write(self):
        with patch("torch.save", wraps=torch.save) as save:
            self.run_training()
        self.assertEqual(list(self.snapshots.iterdir()), [self.archive(7)])
        self.assertTrue(self.archive(7).samefile(self.ckpt))
        self.assertEqual(save.call_count, 5)  # 2, 4, 6, 7 and final.pt

    def test_async_snapshot_captures_weights_before_next_update(self):
        model = train.PRoXAI(train.Config(dim=32, hidden_dim=64, n_layers=1,
                                         n_heads=4, n_kv_heads=2, vocab_size=128))
        original = model.tok_emb.weight.detach().clone()
        args = argparse.Namespace(model_name="test", stage="pretrain", compact_adam=False,
                                  snapshot_weights_only=True)
        saver = train.AsyncSaver()
        with patch.object(model, "state_dict", wraps=model.state_dict) as state:
            saver.save_async(None, model, None, 1, 2, args, archive=self.archive(1))
            with torch.no_grad():
                model.tok_emb.weight.add_(1)
            saver.wait()
            state.assert_called_once()
        payload = torch.load(self.archive(1), weights_only=True)
        torch.testing.assert_close(payload["model"]["tok_emb.weight"], original)
        self.assertFalse(self.ckpt.exists())

    def test_atomic_failure_and_link_fallback(self):
        def partial_write(payload, out):
            out.write(b"partial")
            raise OSError("disk full")

        with patch("torch.save", side_effect=partial_write), self.assertRaisesRegex(OSError, "disk full"):
            train.publish_snapshot(self.archive(1), {})
        self.assertEqual(list(self.snapshots.iterdir()), [])
        self.ckpt.write_bytes(b"complete")
        with patch("os.link", side_effect=OSError(errno.EXDEV, "cross-device link")):
            train.publish_snapshot(self.archive(1), {}, source=self.ckpt)
        self.assertEqual(self.archive(1).read_bytes(), b"complete")
        self.assertEqual(list(self.snapshots.iterdir()), [self.archive(1)])

    def test_invalid_schedule(self):
        for flag, value in (("--snapshot-steps", "1,,2"), ("--snapshot-steps", "0"),
                            ("--snapshot-steps", "x"), ("--snapshot-every", "-1")):
            with self.subTest(flag=flag, value=value), patch("sys.argv", ["train.py", "--stage", "pretrain", flag, value]), \
                    patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit) as error:
                train.get_args()
            self.assertEqual(error.exception.code, 2)
