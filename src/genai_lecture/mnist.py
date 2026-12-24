"""Read the original MNIST IDX files without torchvision or implicit transforms."""

import gzip
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve

import numpy as np
import torch


BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"


def _cached_file(directory, name):
    path = directory / name
    if not path.is_file():
        # An interrupted download must not become the next run's cache hit.
        with NamedTemporaryFile(dir=directory, delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            urlretrieve(BASE_URL + name, partial)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    return path


def _read_split(directory, prefix):
    with gzip.open(_cached_file(directory, f"{prefix}-images-idx3-ubyte.gz"), "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051 or (rows, cols) != (28, 28):
            raise ValueError(f"Invalid MNIST image header for {prefix}")
        pixels = np.frombuffer(f.read(), dtype=np.uint8).copy().reshape(count, 1, rows, cols)
    with gzip.open(_cached_file(directory, f"{prefix}-labels-idx1-ubyte.gz"), "rb") as f:
        magic, n_labels = struct.unpack(">II", f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)
        if magic != 2049 or n_labels != count or len(labels) != count:
            raise ValueError(f"Invalid or mismatched MNIST labels for {prefix}")
    return torch.from_numpy(pixels), torch.from_numpy(labels)


def load_mnist(data_dir):
    """Return train/test pairs of N×1×28×28 byte images and integer class labels.

    ``data_dir`` is the directory containing the four compressed IDX files. Only
    missing files are fetched. Scaling or other modeling choices belong to the caller.
    """
    directory = Path(data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return _read_split(directory, "train"), _read_split(directory, "t10k")
