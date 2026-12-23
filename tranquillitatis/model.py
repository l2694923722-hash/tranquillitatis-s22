"""Tranquillitatis v1, small S22 reference. Batch first, FP32 by default."""
import math

import torch
from torch import nn
from torch.nn import functional as F


VOCAB = 8192
WIDTH = 128
STATE = 128
PARAMETERS = 2_552_960
PAD, BOS, EOS = 0, 1, 2


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def affine_scan(a, b, initial, *, serial=False):
    """Inclusive prefix of s[t] = b[t] + a[t] * s[t-1]. Time is axis 1."""
    if serial:
        s, steps = initial, []
        for keep, write in zip(a.unbind(1), b.unbind(1)):
            s = write + keep * s
            steps.append(s)
        return torch.stack(steps, dim=1)

    length = b.size(1)
    if length == 1:
        return b + a * initial[:, None]
    # Fold the incoming carry into the first offset. Compose adjacent
    # intervals in chronological order, doubling their span each round.
    y = torch.cat((b[:, :1] + a[:, :1] * initial[:, None], b[:, 1:]), 1)
    span = 1
    while span < length:
        y = torch.cat((y[:, :span], y[:, span:] + a[:, span:] * y[:, :-span]), 1)
        if span * 2 < length:
            a = torch.cat((a[:, :span], a[:, span:] * a[:, :-span]), 1)
        span *= 2
    return y


class SquaredReLU(nn.Module):
    def forward(self, x):
        return x.relu().square()


class OutputHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.original = nn.Linear(WIDTH, VOCAB)
        self.inner = nn.Linear(WIDTH, 4, bias=False)
        self.outer = nn.Linear(4, VOCAB, bias=False)
        nn.init.zeros_(self.original.bias)
        nn.init.zeros_(self.outer.weight)

    def forward(self, x):
        return self.original(x) + self.outer(F.silu(self.inner(x)))


class Block(nn.Module):
    def __init__(self, channels, ff_width):
        super().__init__()
        self.channels = channels
        self.normal = nn.LayerNorm(WIDTH, eps=1e-6)
        self.project = nn.Linear(WIDTH, WIDTH + 2 * channels)
        self.read = nn.Linear(channels, WIDTH, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH, eps=1e-6),
            nn.Linear(WIDTH, ff_width, bias=False),
            SquaredReLU(),
            nn.Linear(ff_width, WIDTH, bias=False),
        )
        with torch.no_grad():
            levels = torch.tensor([-2.0, 0.0, 1.4, 2.7])
            self.project.bias[WIDTH:WIDTH + channels].copy_(
                levels.repeat_interleave(channels // 4)
            )

    def forward(self, x, carry, valid, cue=None, *, serial=False):
        c = self.channels
        v, d, r = self.project(self.normal(x)).split((WIDTH, c, c), -1)
        groups = WIDTH // c
        write = v.tanh().unflatten(-1, (groups, c)).sum(-2) * (1 / math.sqrt(groups))
        if cue is not None:
            write = write + 3.25 * cue
            d = d + 1.8
        keep = torch.where(valid, d.sigmoid(), 1.0)
        states = affine_scan(keep, (1 - keep) * write, carry, serial=serial)
        # A token reads the incoming state, then updates the carry for the next one.
        prev = torch.cat((carry[:, None], states[:, :-1]), 1)
        if cue is None:
            prev = rms(prev)
        else:
            prev = rms(prev.unflatten(-1, (4, 16))).flatten(-2)
        gated = r.sigmoid() * prev
        x = x + self.read(gated)
        if cue is not None:
            x = torch.cat((x[..., :c] + 4.25 * gated, x[..., c:]), -1)
        return x + self.ff(x), states[:, -1]


class Tranquillitatis(nn.Module):
    """S22 small model. State layout is 32 + 32 + 64 in execution order."""

    def __init__(self, seed=41011):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, WIDTH, padding_idx=PAD)
        self.head = OutputHead()
        # Independent random draws for input and output. This local seed only
        # controls these two tables. Seed the CPU generator for all other layers.
        gen = torch.Generator().manual_seed(seed + 1)
        with torch.no_grad():
            self.emb.weight.normal_(0, 0.02, generator=gen)
            self.head.original.weight.normal_(0, 0.02, generator=gen)
            self.emb.weight[PAD].zero_()
        anchor = self.head.original.weight.detach()[:, :64].contiguous()
        self.register_buffer("anchor", anchor)
        self.register_buffer("prior", torch.zeros(VOCAB))
        # Retain checkpoint indices. The cue block (index 1) executes LAST.
        self.layers = nn.ModuleList([Block(32, 409), Block(64, 409), Block(32, 408)])

    def forward(self, ids, state=None, *, last_only=False, serial=False):
        """Return logits [B,T,8192] or [B,1,8192] and the next carry [B,128]."""
        if ids.ndim != 2 or ids.shape[0] < 1 or ids.shape[1] < 1 or ids.dtype != torch.long:
            raise ValueError("Expected a nonempty [batch,time] int64 token tensor")
        emb = self.emb(ids)
        if state is None:
            state = emb.new_zeros((len(ids), STATE))
        if state.shape != (len(ids), STATE) or state.dtype != emb.dtype or state.device != emb.device:
            raise ValueError("Carry must be [batch,128] with model dtype and device")
        valid = ids.unsqueeze(-1).ne(PAD)
        out = self.head.original.weight
        lookup = F.embedding(ids, out[:, :64])
        delta = lookup - F.embedding(ids, self.anchor)
        h = rms(torch.cat((emb[..., :64] + torch.where(valid, 0.5 * delta, 0.0),
                           emb[..., 64:]), -1))

        a, b, c = state.split((32, 32, 64), 1)
        h, a = self.layers[0](h, a, valid, serial=serial)
        h, b = self.layers[2](h, b, valid, serial=serial)
        p = self.prior[ids]
        p = p - 0.2 * F.relu(p - 1.5)
        # Keep the two gradient paths separate, as in the training graph.
        cue = rms(F.embedding(ids, out[:, :64])) * (2 * torch.sigmoid(2.0 - p)).unsqueeze(-1)
        h, c = self.layers[1](h, c, valid, cue, serial=serial)
        features = rms(h) * 2.2
        logits = self.head(features[:, -1:] if last_only else features) + self.prior
        return logits, torch.cat((a, b, c), dim=1)
