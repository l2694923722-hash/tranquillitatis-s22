"""WhiteMoonsoil Tranquillitatis v1 small reference implementation."""
from pathlib import Path
import struct

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from .model import BOS, EOS, PAD, PARAMETERS, STATE, VOCAB, Tranquillitatis

ASSETS = Path(__file__).resolve().parents[1] / "assets"
WEIGHTS = ASSETS / "omega-2.55m.safetensors"
TOKENIZER = ASSETS / "tokenizer.json"
_CARRY = struct.Struct("<128f")


def load_model(path=WEIGHTS):
    model = Tranquillitatis()
    model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return model.eval()


def tokenizer():
    return Tokenizer.from_file(str(TOKENIZER))


def pack(state):
    """Serialize one stream. Model identity and stream position are external."""
    if state.shape != (1, STATE) or state.dtype != torch.float32:
        raise ValueError("Expected one [1,128] FP32 state")
    if not torch.isfinite(state).all():
        raise ValueError("State must be finite")
    return _CARRY.pack(*state.detach().cpu()[0].tolist())


def unpack(data):
    """Parse a 512-byte raw, little-endian FP32 payload for a known checkpoint."""
    if not isinstance(data, (bytes, bytearray)) or len(data) != _CARRY.size:
        raise ValueError("Expected exactly 512 bytes")
    s = torch.tensor([_CARRY.unpack(data)], dtype=torch.float32)
    if not torch.isfinite(s).all():
        raise ValueError("State must be finite")
    return s
