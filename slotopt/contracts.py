"""Fixed-width interfaces for one ciphertext in ideal slot arithmetic."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .compiler import Layout


@dataclass(frozen=True, slots=True)
class Value:
    tensor: str
    feature: int
    token: int

    def __post_init__(self):
        if not isinstance(self.tensor, str) or not self.tensor.strip():
            raise ValueError("a tensor name is required")
        if any(type(i) is not int or i < 0 for i in (self.feature, self.token)):
            raise ValueError("feature and token must be nonnegative integers")


class Special(Enum):
    ZERO = "zero"
    ANY = "unspecified"


ZERO, ANY = Special.ZERO, Special.ANY


@dataclass(frozen=True)
class Contract:
    """A repeated Value names the same logical element, including across outputs."""

    slots: tuple[Value | Special, ...]

    def __post_init__(self):
        if not isinstance(self.slots, tuple) or not self.slots:
            raise ValueError("a nonempty tuple of slots is required")
        if not all(isinstance(x, (Value, Special)) for x in self.slots):
            raise ValueError("expected Value, ZERO or ANY")

    def check(self, actual, tensors, *, final=False):
        """Check a concrete ideal vector against independent feature-by-token data."""
        import numpy as np

        vector = np.asarray(actual, dtype=object)
        if vector.shape != (len(self.slots),):
            raise ValueError("wrong physical vector shape")
        for i, slot in enumerate(self.slots):
            if slot is ANY:
                if final:
                    raise ValueError(f"slot {i}: unspecified final output")
                continue
            if slot is ZERO:
                expected = 0
            else:
                source = tensors.get(slot.tensor)
                if (np.ndim(source) != 2 or slot.feature >= np.shape(source)[0]
                        or slot.token >= np.shape(source)[1]):
                    raise ValueError(f"slot {i}: missing logical element {slot}")
                expected = np.asarray(source)[slot.feature, slot.token]
            if vector[i] != expected:
                raise ValueError(f"slot {i}: {slot} expected {expected}, got {vector[i]}")


def check_outputs(contracts, vectors, tensors):
    """Every returned ciphertext is ordered and fully specified."""
    if not contracts or len(contracts) != len(vectors):
        raise ValueError("wrong number of outputs")
    for i, (contract, actual) in enumerate(zip(contracts, vectors, strict=True)):
        try:
            contract.check(actual, tensors, final=True)
        except ValueError as error:
            raise ValueError(f"output {i}, {error}") from error


def _indexed(name, layout, feature):
    return Contract(tuple(Value(name, feature(i // layout.batch), i % layout.batch)
                          for i in range(layout.slots)))


def periodic(name: str, layout: Layout):
    return _indexed(name, layout, lambda j: j % layout.n)


def adjacent(name: str, layout: Layout):
    return _indexed(name, layout, lambda j: (j // layout.replication) % layout.n)


def shifted(name: str, layout: Layout):
    n, r = layout.n, layout.replication
    return _indexed(name, layout, lambda j: (j + ((j // n) % r) * (n // r)) % n)


def stacked(name: str, layout: Layout, blocks=(0, 1, 2, 3)):
    """Describe the four physical tiles using explicit logical row-block IDs.

    The spec supplies the order independently of the compiler. For example,
    (0,1,2,1) describes three projections with a copy in the last tile.
    """
    n = layout.n
    if layout.replication != 1 or layout.slots % (4 * n * layout.batch):
        raise ValueError("expected whole groups of four ordinary tiles")
    if len(blocks) != 4 or any(type(k) is not int or not 0 <= k < 4 for k in blocks):
        raise ValueError("expected four block IDs in [0,4)")
    return _indexed(name, layout, lambda j: blocks[(j // n) % 4] * n + j % n)
