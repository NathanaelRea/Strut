"""Versioned, independent streams. Never seed from Python's salted hash()."""

from hashlib import sha256
from random import Random

VERSION = 1


def derive(seed: int, name: str) -> int:
    key = f"strut-simulation/{VERSION}/{seed}/{name}".encode()
    return int.from_bytes(sha256(key).digest()[:8], "big")


def stream(seed: int, name: str) -> Random:
    return Random(derive(seed, name))
