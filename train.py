"""Small, self-contained CPU training example, with a causal token-frequency prior."""
import argparse
import math
from pathlib import Path

import torch
from safetensors.torch import save_model
from torch.nn import functional as F

from tranquillitatis import BOS, EOS, VOCAB, Tranquillitatis, tokenizer

SAMPLE = Path(__file__).resolve().parent / "examples/field-notes.txt"


@torch.no_grad()
def observe(model, counts, targets):
    # Call AFTER the optimizer update. Never update this buffer during evaluation.
    ids = targets.flatten()
    counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=counts.dtype))
    z = counts.log1p()
    base = (z - z.mean()) * 0.7
    model.prior.copy_(base)
    model.prior.add_(F.relu(base - 1.5), alpha=0.25)


def schedule(step, steps):
    tail = steps // 2
    if step < steps - tail:
        return 1.0
    return 0.55 + 0.45 * math.cos(math.pi * (step - steps + tail + 1) / tail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=SAMPLE, help="UTF-8 training text")
    parser.add_argument("--output", type=Path, required=True, help="new .safetensors file")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=41011)
    args = parser.parse_args()
    if min(args.steps, args.length, args.batch) < 1:
        parser.error("Steps, batch and length must be positive")
    if args.output.suffix != ".safetensors" or args.output.exists():
        parser.error("Choose a new .safetensors filename")
    tokens = tokenizer().encode(args.file.read_text(encoding="utf-8"),
                                add_special_tokens=False).ids
    if not tokens or min(tokens) < 4:
        parser.error("Use nonempty plain text without special tokens")
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(args.seed)
    model = Tranquillitatis(args.seed)
    data = torch.tensor([BOS] + tokens + [EOS])
    counts = torch.zeros(VOCAB)
    # Shared vocabulary matrices, bias and residual output projections use
    # the second rate. These defaults are illustrative on the included sample.
    body, vocab = [], []
    for p in model.parameters():
        (vocab if p.size(0) == VOCAB else body).append(p)
    rates = (0.0033, 0.0025)
    opt = torch.optim.AdamW([{"params": body}, {"params": vocab}],
                            betas=(0.9, 0.9999), weight_decay=0.01)
    span = args.batch * args.length
    positions = torch.arange(span + 1)
    print(f"{data.numel()} corpus tokens (cycled), {span * args.steps} prediction targets")
    for step in range(args.steps):
        seq = data[(positions + step * span) % data.numel()]
        x = seq[:-1].view(args.batch, args.length)
        y = seq[1:].view_as(x)
        for group, rate in zip(opt.param_groups, rates):
            group["lr"] = rate * schedule(step, args.steps)
        opt.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        observe(model, counts, y)
        if step == 0 or (step + 1) % 10 == 0 or step + 1 == args.steps:
            print(f"step {step + 1:4}   train CE {loss.item():.5f}   grad {grad.item():.4f}")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save_model(model, str(args.output))
    print("Saved", args.output)


if __name__ == "__main__":
    main()
