"""Offline S22 acceptance tests. Run from the repository root."""
import json
from pathlib import Path
import unittest

import torch
from torch.nn import functional as F

from train import observe
from tranquillitatis import (PARAMETERS, VOCAB, Tranquillitatis, load_model,
                              pack, tokenizer, unpack)
from score import evaluate

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


class Reference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_model()
        cls.x = torch.randint(1, VOCAB, (2, 37), generator=torch.Generator().manual_seed(77))
        cls.s = torch.linspace(-0.3, 0.3, 256).view(2, 128)

    def test_dimensions(self):
        self.assertEqual(sum(t.numel() for t in self.m.parameters()), PARAMETERS)
        self.assertEqual(sum(t.numel() for t in self.m.buffers()), 8192 * 65)
        self.assertEqual(tokenizer().get_vocab_size(), VOCAB)
        with torch.no_grad():
            for n in (1, 89, 1024):
                out, s = self.m(torch.ones(1, n, dtype=torch.long), last_only=True)
                self.assertEqual(list(out.shape), [1, 1, VOCAB])
                self.assertEqual(s.untyped_storage().nbytes(), 512)
                self.assertEqual(len(pack(s)), 512)

    @torch.no_grad()
    def test_archived_reference(self):
        ref = json.loads((ROOT / "examples/reference.json").read_bytes())
        x = torch.tensor([ref["ids"]])
        logits, state = self.m(x, torch.arange(128).float().view(1, 128) / 256)
        torch.testing.assert_close(logits[0, :, ref["positions"]], torch.tensor(ref["logits"]),
                                   rtol=1e-5, atol=3e-5)
        torch.testing.assert_close(state[0], torch.tensor(ref["state"]), rtol=1e-5, atol=3e-6)

    @torch.no_grad()
    def test_read_then_write_and_segmentation(self):
        y, final = self.m(self.x, self.s)
        carry = self.s.clone()
        pieces = []
        for piece in self.x.split((1, 3, 8, 7, 18), dim=1):
            out, carry = self.m(piece, carry)
            pieces.append(out)
        sequential, last = self.m(self.x, self.s, serial=True)
        for value in (torch.cat(pieces, dim=1), sequential):
            torch.testing.assert_close(y, value, rtol=2e-5, atol=5e-5)
        for value in (carry, last):
            torch.testing.assert_close(final, value, rtol=1e-5, atol=4e-6)

    @torch.no_grad()
    def test_causality_and_batch_isolation(self):
        y, s = self.m(self.x, self.s)
        x = self.x.clone()
        x[0, 19:] = 4
        z, v = self.m(x, self.s)
        self.assertTrue(torch.equal(y[0, :19], z[0, :19]))
        self.assertTrue(torch.equal(y[1], z[1]) and torch.equal(s[1], v[1]))

    @torch.no_grad()
    def test_padding_keeps_carry(self):
        _, s = self.m(torch.zeros_like(self.x), self.s)
        self.assertTrue(torch.equal(s, self.s))
        pad = F.pad(self.x, (3, 2))
        y, end = self.m(self.x, self.s)
        z, after = self.m(pad, self.s)
        torch.testing.assert_close(y, z[:, 3:-2], rtol=2e-5, atol=5e-5)
        torch.testing.assert_close(end, after, rtol=1e-5, atol=4e-6)

    @torch.no_grad()
    def test_carry_and_reset(self):
        _, start = self.m(self.x[:1, :23])
        tail = self.x[:1, 23:]
        y, a = self.m(tail, start)
        z, b = self.m(tail, unpack(pack(start)))
        reset, _ = self.m(tail)
        self.assertTrue(torch.equal(y, z) and torch.equal(a, b))
        self.assertFalse(torch.equal(y, reset))

    def test_invalid_carry(self):
        for raw in [bytes(511), bytes(513), bytes([255]) * 512]:
            with self.assertRaises(ValueError):
                unpack(raw)
        with self.assertRaises(ValueError):
            pack(self.s)
        with self.assertRaises(ValueError):
            self.m(self.x, self.s[:1])

    def test_training_path(self):
        model = Tranquillitatis().train()
        x, y = self.x[:, :-1], self.x[:, 1:]
        logits, _ = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        for param in model.parameters():
            self.assertTrue(param.grad is not None and torch.isfinite(param.grad).all())
        self.assertFalse(model.prior.any())
        counts = torch.zeros(VOCAB)
        observe(model, counts, y)
        self.assertEqual(counts.sum().item(), y.numel())
        self.assertTrue(model.prior.any())

    def test_tokenization_and_loss(self):
        t = tokenizer()
        text = "月亮 / Wednesday / 17.5"
        ids = t.encode(text, add_special_tokens=False).ids
        self.assertEqual(t.decode(ids), text)
        a, b = evaluate(self.m, [1] + ids, len(ids))
        self.assertEqual(a, b)
        self.assertGreater(a, 0)


if __name__ == "__main__":
    unittest.main()
