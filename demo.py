"""Run a prefix in one process. Verify a continuation in another."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CUTS = (1024, 8192, 32768, 131072)
PROBE = 32


def sha(data):
    return hashlib.sha256(data).hexdigest()


def text_ids(path, limit):
    from tranquillitatis import BOS, tokenizer

    text = (path or HERE / "examples/field-notes.txt").read_text(encoding="utf-8")
    ids = tokenizer().encode(text, add_special_tokens=False).ids
    if not ids:
        raise ValueError("Empty input")
    if path is None:
        ids *= (limit + len(ids) - 1) // len(ids)
    if len(ids) + 1 < limit:
        raise ValueError(f"Need {limit} tokens including BOS. Try --quick or a longer file.")
    return [BOS] + ids[:limit - 1]


def worker(mode, folder, cuts, path):
    import torch
    from tranquillitatis import WEIGHTS, load_model, pack, unpack

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = load_model()
    model_id = sha(WEIGHTS.read_bytes())

    def probe(state, tail):
        logits, end = model(torch.tensor([tail]), state)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite logits")
        raw = logits[0].numpy().astype("<f4", copy=False).tobytes()
        return {"logits": sha(raw), "end": sha(pack(end)),
                "top1": logits.argmax(-1)[0].tolist()}

    with torch.inference_mode():
        if mode == "write":
            tokens = text_ids(path, max(cuts) + PROBE)
            state = None
            for start in range(0, max(cuts), 256):
                n = start + 256
                _, state = model(torch.tensor([tokens[start:n]]), state, last_only=True)
                if n not in cuts:
                    continue
                tail = tokens[n:n + PROBE]
                data = pack(state)
                if len(data) != 512:
                    raise RuntimeError("Unexpected carry size")
                (folder / f"{n}.bin").write_bytes(data)
                ref = probe(state, tail)
                reset = probe(None, tail)
                record = {"weights": model_id, "sha256": sha(data), "tail": tail,
                          "reference": ref, "reset": reset}
                (folder / f"{n}.json").write_text(json.dumps(record), encoding="utf-8")
            return

        for n in cuts:
            # This branch never tokenizes or replays earlier positions.
            record = json.loads((folder / f"{n}.json").read_bytes())
            data = (folder / f"{n}.bin").read_bytes()
            if model_id != record["weights"] or sha(data) != record["sha256"]:
                raise ValueError("Mismatched model or damaged carry")
            actual = probe(unpack(data), record["tail"])
            if actual != record["reference"]:
                raise RuntimeError(f"At {n} tokens, resumed scores or end state differ")
            changes = sum(x != y for x, y in zip(actual["top1"], record["reset"]["top1"]))
            print(f"{n:>7} tokens   {len(data)} B   scores + state MATCH   "
                  f"reset changed {changes:2}/{PROBE} top choices")
            (folder / f"{n}-restored.json").write_text(json.dumps(actual), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="only check the first 1024 tokens")
    p.add_argument("--file", type=Path, help="long UTF-8 text instead of the repeated sample")
    p.add_argument("--output", type=Path, help="keep states and reference data in a NEW folder")
    p.add_argument("--worker", choices=("write", "read"), help=argparse.SUPPRESS)
    args = p.parse_args()
    cuts = CUTS[:1] if args.quick else CUTS
    if args.worker:
        worker(args.worker, args.output, cuts, args.file)
        return
    with tempfile.TemporaryDirectory() as tmp:
        folder = args.output or Path(tmp)
        if args.output:
            folder.mkdir(parents=True, exist_ok=False)
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--output", str(folder)]
        if args.quick:
            cmd.append("--quick")
        extra = ["--file", str(args.file)] if args.file else []
        print("CPU / FP32   prefix source: " + ("local file" if extra else "repeated sample"),
              flush=True)
        subprocess.run(cmd + ["--worker", "write"] + extra, check=True)
        # Writer has exited. Reader gets no path to the prefix.
        subprocess.run(cmd + ["--worker", "read"], check=True)
        print("PASS   same checkpoint, same supplied continuation, separate processes.")


if __name__ == "__main__":
    main()
