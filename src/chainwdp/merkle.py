"""Domain-separated SHA-256 Merkle trees with duplicate-last padding."""

from hashlib import sha256

import numpy as np


def _leaf(data):
    return sha256(b"\x00" + data).digest()


def _node(left, right):
    return sha256(b"\x01" + left + right).digest()


class Tree:
    def __init__(self, leaves):
        level = [_leaf(leaf) for leaf in leaves]
        if not level:
            raise ValueError("Merkle tree requires at least one leaf")
        self.levels = [level]
        while len(level) > 1:
            level = [
                _node(level[i], level[min(i + 1, len(level) - 1)]) for i in range(0, len(level), 2)
            ]
            self.levels.append(level)

    @property
    def root(self):
        return self.levels[-1][0]

    def proof(self, i):
        if not 0 <= i < len(self.levels[0]):
            raise IndexError(i)
        path = []
        for level in self.levels[:-1]:
            path.append(level[min(i ^ 1, len(level) - 1)])
            i //= 2
        return path


def root(leaves):
    return Tree(leaves).root


def proof(leaves, i):
    return Tree(leaves).proof(i)


def verify(root, leaf, i, proof):
    if i < 0:
        return False
    h = _leaf(leaf)
    for sibling in proof:
        if len(sibling) != 32:
            return False
        h = _node(sibling, h) if i & 1 else _node(h, sibling)
        i //= 2
    return i == 0 and h == root


def record_leaf(index, x, label, salt):
    if not isinstance(salt, bytes) or len(salt) != 32:
        raise ValueError("record salt must be 32 bytes")
    return sha256(
        b"ChainWDP:record:v1\x00"
        + int(index).to_bytes(8, "big")
        + salt
        + np.asarray(x, dtype="<f4").tobytes()
        + np.asarray(label, dtype="<i8").tobytes()
    ).digest()
