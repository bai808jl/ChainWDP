"""Official MedMNIST inputs and capacity-constrained institution partitions."""

from hashlib import sha256
from pathlib import Path
import urllib.request

import numpy as np
import torch


INFO = {
    "bloodmnist": dict(
        classes=8,
        sizes=[11959, 1712, 3421],
        sha256="062023e186f537e26b3c21ea3b2614ddfc475e8a14825dfd20663bbb7e37bddc",
    ),
    "pathmnist": dict(
        classes=9,
        sizes=[89996, 10004, 7180],
        sha256="81823f52dc622e69db2db4c72f8e8e617938dd6864d3c1f23d4e49724a28ea72",
    ),
}


def file_hash(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(dataset, directory):
    """Fetch one official 28-pixel archive and verify its content hash."""
    info = INFO[dataset]
    path = Path(directory) / f"{dataset}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if file_hash(path) != info["sha256"]:
            raise ValueError(f"Dataset checksum mismatch: {path}")
        return path
    url = f"https://zenodo.org/records/10519652/files/{dataset}.npz?download=1"
    temporary = path.with_suffix(".part")
    request = urllib.request.Request(url, headers={"User-Agent": "ChainWDP"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as stream:
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            stream.write(chunk)
    if file_hash(temporary) != info["sha256"]:
        raise ValueError("Downloaded archive checksum mismatch")
    temporary.replace(path)
    return path


def load_data(dataset, directory):
    info = INFO[dataset]
    path = Path(directory) / f"{dataset}.npz"
    if file_hash(path) != info["sha256"]:
        raise ValueError(f"Dataset checksum mismatch: {path}")
    tensors = []
    with np.load(path, allow_pickle=False) as archive:
        for split, size in zip(["train", "val", "test"], info["sizes"], strict=True):
            images = archive[f"{split}_images"]
            labels = archive[f"{split}_labels"].reshape(-1)
            if images.shape != (size, 28, 28, 3) or len(labels) != size:
                raise ValueError(f"Unexpected {dataset} {split} shape")
            if set(labels) != set(range(info["classes"])):
                raise ValueError("Unexpected label range")
            x = torch.from_numpy(images.copy()).permute(0, 3, 1, 2).contiguous().float()
            x.div_(255.0).sub_(0.5).div_(0.5)
            tensors.extend([x, torch.from_numpy(labels.copy()).long()])
    return tuple(tensors)


def partition(labels, users=10, seed=600, alpha=0.5):
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) < users or users < 1 or alpha <= 0:
        raise ValueError("Invalid institution partition")
    classes = int(labels.max()) + 1
    rng = np.random.default_rng(seed)
    capacity = np.full(users, len(labels) // users, dtype=int)
    capacity[: len(labels) % users] += 1
    remaining = capacity.copy()
    weights = rng.dirichlet(np.full(users, alpha), size=classes).T
    rows = [[] for _ in range(users)]
    for index in rng.permutation(len(labels)):
        probabilities = weights[:, labels[index]] * (remaining > 0)
        probabilities /= probabilities.sum()
        client = int(rng.choice(users, p=probabilities))
        rows[client].append(int(index))
        remaining[client] -= 1
    return [torch.as_tensor(row, dtype=torch.long) for row in rows]
