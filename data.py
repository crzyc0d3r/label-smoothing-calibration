"""Official checksum-verified Fashion-MNIST IDX loading and an offline fixture."""
from __future__ import annotations

import gzip
import hashlib
import struct
from pathlib import Path
from urllib.request import urlopen

import numpy as np

BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FILES = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def parse_idx(images: bytes, labels: bytes):
    if len(images) < 16 or len(labels) < 8:
        raise ValueError("Truncated IDX header")
    image_magic, count, rows, columns = struct.unpack(">IIII", images[:16])
    label_magic, label_count = struct.unpack(">II", labels[:8])
    if (image_magic, label_magic, rows, columns) != (2051, 2049, 28, 28):
        raise ValueError("Invalid Fashion-MNIST IDX format")
    if count != label_count or count < 1 or len(images) != 16 + count * 784 or len(labels) != 8 + count:
        raise ValueError("IDX record count or payload mismatch")
    x = np.frombuffer(images, dtype=np.uint8, offset=16).reshape(count, 784)
    y = np.frombuffer(labels, dtype=np.uint8, offset=8)
    if np.any(y >= 10):
        raise ValueError("Invalid Fashion-MNIST class")
    return x, y


def fashion(cache: Path, train_size: int, test_size: int, seed: int, download: bool):
    cache = Path(cache)
    for name, expected in FILES.items():
        path = cache / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Missing {path}; pass --download to fetch official data")
            with urlopen(BASE_URL + name, timeout=60) as response:
                compressed = response.read()
            if hashlib.md5(compressed, usedforsecurity=False).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {name}")
            cache.mkdir(parents=True, exist_ok=True)
            path.write_bytes(compressed)
        if hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for cached {name}")
    splits = []
    rng = np.random.default_rng(seed)
    for kind, size in (("train", train_size), ("t10k", test_size)):
        x, y = parse_idx(gzip.decompress((cache / f"{kind}-images-idx3-ubyte.gz").read_bytes()),
                         gzip.decompress((cache / f"{kind}-labels-idx1-ubyte.gz").read_bytes()))
        if not 1 <= size <= len(y):
            raise ValueError(f"Requested {kind} subset exceeds dataset size")
        indices = rng.choice(len(y), size=size, replace=False)
        splits.extend((x[indices].astype(float) / 255.0, y[indices]))
    return tuple(splits)


def synthetic(train_size: int, test_size: int, seed: int):
    """Independent examples share class prototypes; this is not image data."""
    rng = np.random.default_rng(seed)
    prototypes = rng.normal(size=(10, 24))
    splits = []
    for size in (train_size, test_size):
        y = rng.integers(0, 10, size=size)
        x = prototypes[y] + rng.normal(scale=0.9, size=(size, 24))
        splits.extend((x, y))
    return tuple(splits)
