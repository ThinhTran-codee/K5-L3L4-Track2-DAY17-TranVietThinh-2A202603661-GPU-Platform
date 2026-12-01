"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.
There are two separate problems in the code below.
"""
from __future__ import annotations

import hashlib


def shard_key(parcel_id: str) -> str:
    # Use the full unique parcel_id ("HCM-0042-0000137") instead of depot prefix
    # so skewed depots (HCM/HN) do not overload a single worker.
    return parcel_id


def shard_of(key: str, n: int) -> int:
    # Deterministic hash across spawned processes (avoids per-process PYTHONHASHSEED).
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % n
