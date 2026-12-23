"""Check the shipped bytes with the Python standard library only."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parent
manifest = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
seen = set()
for entry in manifest:
    expected, name = entry.split("  ", 1)
    file = (root / name).resolve()
    if root not in file.parents or file in seen or not file.is_file():
        raise SystemExit(f"Missing or invalid entry: {name}")
    if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Digest mismatch: {name}")
    seen.add(file)
for name in ("tranquillitatis/model.py", "assets/omega-2.55m.safetensors",
             "assets/tokenizer.json", "demo.py", "tests/test_reference.py"):
    if (root / name).resolve() not in seen:
        raise SystemExit(f"Missing manifest entry: {name}")
print(f"OK   {len(seen)} listed files match SHA256SUMS")
