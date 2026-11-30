"""Atomic checkpoints and JSON output."""

import json
import os
from pathlib import Path
import tempfile
import time
import numpy as np


def save_npz(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, **values)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(100):
            try:
                os.replace(name, path)
                break
            except PermissionError:
                if attempt == 99:
                    raise
                time.sleep(0.05)
    finally:
        Path(name).unlink(missing_ok=True)


def checkpoint_write(path, model, momentum, state, fingerprint):
    save_npz(
        path,
        model=model,
        momentum=momentum,
        state=np.array(json.dumps(state, allow_nan=False)),
        fingerprint=np.array(fingerprint),
    )


def checkpoint_read(path, fingerprint):
    with np.load(path, allow_pickle=False) as z:
        assert (
            str(z["fingerprint"]) == fingerprint
        ), "Checkpoint belongs to another frozen configuration"
        return z["model"].copy(), z["momentum"].copy(), json.loads(str(z["state"]))


def write_state(path, obj):
    """Publish complete JSON, retrying transient Windows reader/delete conflicts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        for attempt in range(40):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 39:
                    raise
                time.sleep(0.05)
    finally:
        tmp.unlink(missing_ok=True)
