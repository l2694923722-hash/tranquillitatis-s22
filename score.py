"""Compare streaming next-token loss against periodic state reset on a UTF-8 file."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from tranquillitatis import BOS, WEIGHTS, load_model, tokenizer


@torch.inference_mode()
def evaluate(model, ids, chunk):
    carry = None
    losses = [0.0, 0.0]
    for start in range(0, len(ids) - 1, chunk):
        seq = torch.tensor([ids[start:start + chunk + 1]])
        x, y = seq[:, :-1], seq[:, 1:].flatten()
        a, carry = model(x, carry)
        b, _ = model(x)
        for j, logits in enumerate((a, b)):
            nll = F.cross_entropy(logits[0], y, reduction="none")
            losses[j] += nll.double().sum().item()
    return losses


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--chunk", type=int, default=64)
    args = p.parse_args()
    if args.chunk < 1:
        p.error("Chunk size must be positive")
    torch.set_num_threads(1)
    data = args.file.read_bytes()
    text = data.decode("utf-8")
    tok = tokenizer()
    ids = tok.encode(text, add_special_tokens=False).ids
    if not ids or min(ids) < 4 or tok.decode(ids) != text:
        p.error("Expected round-tripping UTF-8 text, without special tokens")
    a, b = evaluate(load_model(args.weights), [BOS] + ids, args.chunk)
    denom = math.log(2) * len(data)
    print(json.dumps({"bytes": len(data), "targets": len(ids), "chunk": args.chunk,
                      "stream_bpb": a / denom, "reset_bpb": b / denom,
                      "reset_minus_stream_bpb": (b - a) / denom}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
