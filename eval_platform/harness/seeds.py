"""
Deterministic seed derivation.

The Runner is the only place seeds are generated. Tasks and Providers
consume them. Given (run_seed, item_id, sample_idx), the derived seed
is a 32-bit integer — the same triple always yields the same seed, which
is exactly what we need to reproduce a single sample after the fact.
"""

from __future__ import annotations

import hashlib


def derive_seed(run_seed: int, item_id: str, sample_idx: int) -> int:
    """Stable 32-bit seed from (run_seed, item_id, sample_idx)."""
    blob = f"{run_seed}:{item_id}:{sample_idx}".encode()
    h = hashlib.sha256(blob).digest()
    # Take first 4 bytes, interpret as unsigned 32-bit.
    return int.from_bytes(h[:4], "big")
