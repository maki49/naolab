"""Spin-conserving transitions ordered by spin, hole k, occupied and empty band."""
from copy import copy
from dataclasses import dataclass
from operator import index
from typing import NamedTuple

import numpy as np


def window_sizes(value, name, channels):
    """A scalar selects equal counts. Two counts are always in up, down order."""
    if value is None:
        return (None,)*channels
    if isinstance(value, str):
        value = tuple(int(n) for n in value.split())
        if value and all(n <= 0 for n in value):
            return (None,)*channels
    try:
        values = tuple(index(x) for x in np.atleast_1d(value))
    except TypeError as exc:
        raise ValueError(f"{name} needs integer band counts") from exc
    if len(values) == 1:
        values *= channels
    if len(values) != channels or min(values) < 1:
        raise ValueError(f"{name} requires one positive count or one per spin channel")
    return values


class Block(NamedTuple):
    spin: int
    rows: slice
    occ: slice
    virt: slice
    shape: tuple

    def view(self, x):
        """View the last (flat transition) axis of one or more X vectors."""
        return x[..., self.rows].reshape(*x.shape[:-1], *self.shape)


@dataclass(frozen=True)
class TransitionSpace:
    blocks: tuple
    counts: tuple
    nbands: int
    nk: int

    @classmethod
    def build(cls, occupied, nbands, nk, nocc=None, nvirt=None):
        counts = tuple(map(index, np.atleast_1d(occupied)))
        no = window_sizes(nocc, "nocc", len(counts))
        nv = window_sizes(nvirt, "nvirt", len(counts))
        start, blocks = 0, []
        for s, n in enumerate(counts):
            if not n:
                continue
            i, a = no[s] or n, nv[s] or nbands-n
            if not (0 < i <= n and 0 < a <= nbands-n):
                raise ValueError(f"Transition window exceeds available bands in spin channel {s}")
            end = start+nk*i*a
            blocks.append(Block(s, slice(start, end), slice(n-i, n), slice(n, n+a), (nk, i, a)))
            start = end
        if not blocks:
            raise ValueError("No occupied bands for TDA")
        return cls(tuple(blocks), counts, nbands, nk)

    @property
    def size(self):
        return self.blocks[-1].rows.stop

    @property
    def unrestricted(self):
        return len(self.counts) == 2

    @property
    def windows(self):
        """Active band intervals, including their spin label and Fermi boundary."""
        return tuple((b.spin, b.occ.start, b.occ.stop, b.virt.stop) for b in self.blocks)

    def gaps(self, energies, partner):
        """Energy differences in Ry from occupied k to virtual k+q."""
        e = np.asarray(energies).reshape(len(self.counts), self.nk, self.nbands)
        parts = [e[b.spin, partner, None, b.virt] - e[b.spin, :, b.occ, None] for b in self.blocks]
        return np.concatenate([a.ravel() for a in parts]) if self.unrestricted else parts[0]

    def amplitudes(self, vectors):
        return {b.spin: b.view(vectors) for b in self.blocks}


def unrestricted_orbitals(g):
    """Lift a restricted reference into two spin channels in its original AO gauge."""
    if g.nspin != 1:
        return g
    u = copy(g)
    u.nspin, u.no = 2, [g.no, g.no]
    u.e, u.c = (np.broadcast_to(x, (2, *x.shape)) for x in (g.e, g.c))
    u.occupations = np.stack([g.occupations/2]*2)
    u.spin_density = np.stack([g.density.reshape(g.grid.shape)/2]*2)
    u.nlcc = getattr(g, "nlcc", False)
    u.__dict__.pop("exchange", None)
    return u
