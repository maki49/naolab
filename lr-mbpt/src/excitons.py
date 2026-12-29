"""One-body operators in a basis of finite-momentum TDA excitons."""
from dataclasses import dataclass
from operator import index

import numpy as np

from periodic.mesh import k_partners, same_q


@dataclass(frozen=True)
class ExcitonSector:
    """Bare energies and (spin, valence, conduction, X[root,k,v,c]) views at one Q."""
    g: object
    q: np.ndarray
    partner: np.ndarray
    energies_ry: np.ndarray
    channels: list
    tda: object | None = None
    bse_spin: str | None = None
    gaps_ry: np.ndarray | None = None

    @classmethod
    def from_tda(cls, root):
        s = root.sector
        if getattr(s.g, "nspin", 1) == 1:
            channels = [(0, s.occ, s.virt, root.amplitudes)]
        else:
            x = root.spin_amplitudes
            channels = [(i, v, c, x[i]) for i, _, v, c, _ in s.spin_blocks]
        return cls(s.g, s.q, s.partner, root.energies_ry, channels, tda=s)

    @classmethod
    def from_bse(cls, g, states, nroots):
        """Select TDA roots from the full scalar or spinor KS band window."""
        n = index(nroots)
        if not 1 <= n <= len(states.energies) or np.any(states.y[:, :n]):
            raise ValueError("Select available BSE roots computed with tda=True")
        if g.nspin not in (1, 4) or (getattr(states, "spin", "singlet") == "spinor") != (g.nspin == 4):
            raise ValueError("BSE spin channel and KS orbitals disagree")
        nk, nb = g.e.shape
        x = states.x[:, :n].T.copy().reshape(n, nk, g.no, nb-g.no)
        channels = [(0, slice(0, g.no), slice(g.no, nb), x)]
        partner = k_partners(g.k, g.weights, states.q)
        spin = None if getattr(states, "interpolated", False) else getattr(states, "spin", "singlet")
        return cls(g, states.q, partner, 2*states.energies[:n], channels, bse_spin=spin,
                   gaps_ry=getattr(states, "gaps_ry", None))


def _scattering(X, Y, electron, hole, minus):
    """Initial hole k. The final hole is k in the electron term and k-q in the hole term."""
    # Apply one operator at a time. Batching all phonon branches here
    # would replicate the full set of TDA amplitudes for each branch.
    m, n = len(Y), len(X)
    ye = Y.conj().reshape(m, -1)
    yh = Y[:, minus].conj().reshape(m, -1)
    out = np.empty((*electron.shape[:-3], m, n), np.result_type(X, Y, electron, hole))
    for idx in np.ndindex(out.shape[:-2]):
        e = X @ electron[idx].swapaxes(-1, -2)
        h = hole[idx].swapaxes(-1, -2) @ X
        out[idx] = ye @ e.reshape(n, -1).T - yh @ h.reshape(n, -1).T
    return out


class ExcitonBasis:
    """TDA roots sharing KS orbitals and band windows, in input momentum order."""

    def __init__(self, roots):
        self.roots = tuple(r if isinstance(r, ExcitonSector) else ExcitonSector.from_tda(r) for r in roots)
        if not self.roots:
            raise ValueError("Supply at least one set of TDA roots")
        self.g = self.roots[0].g
        self.q = np.array([r.q for r in self.roots])
        if self.q.shape != (len(self.roots), 3) or np.iscomplexobj(self.q) or not np.isfinite(self.q).all():
            raise ValueError("Expected finite real exciton momenta")
        windows = [ch[:3] for ch in self.roots[0].channels]
        for i, r in enumerate(self.roots):
            if r.g is not self.g:
                raise ValueError("All sectors must share orbitals")
            if np.any(same_q(self.q[:i], self.q[i])):
                raise ValueError("Duplicate exciton momentum")
            if [ch[:3] for ch in r.channels] != windows:
                raise ValueError("All sectors must share the band window")
        offsets = np.cumsum([0, *(len(r.energies_ry) for r in self.roots)])
        self.slices = [slice(i, j) for i, j in zip(offsets, offsets[1:])]
        self.size = offsets[-1]

    def scattering(self, q, p):
        """Yield (final sector, initial sector, block[...,final root,initial root]).

        p[..., (spin), k, bra, ket] transfers +q, from k to k+q. Only collinear
        bands have a spin axis. Spinor matrix elements already include both
        components. Leading dimensions can batch phonon branches.
        """
        g = self.g
        q = np.asarray(q)
        if q.shape != (3,) or np.iscomplexobj(q) or not np.isfinite(q).all():
            raise ValueError("Invalid momentum transfer")
        p = np.asarray(p)
        shape = (*g.e.shape, g.e.shape[-1])
        if p.shape[-len(shape):] != shape or not np.isfinite(p).all():
            raise ValueError("Expected finite p[..., (spin), k, bra, ket] for all KS bands")
        if getattr(g, "nspin", 1) != 2:
            p = np.expand_dims(p, -4)
        minus = k_partners(g.k, g.weights, -q)
        for i, r in enumerate(self.roots):
            for j in np.flatnonzero(same_q(self.q, self.q[i]+q)):
                block = 0
                for (spin, v, c, X), (_, _, _, Y) in zip(r.channels, self.roots[j].channels):
                    op = p[..., spin, :, :, :]
                    block += _scattering(X, Y, op[..., r.partner, c, c], op[..., minus, v, v], minus)
                yield j, i, block

    def one_body(self, q, p, *, ncells):
        """Normal-ordered band operator with transfer +q, ground state first."""
        nspin = getattr(self.g, "nspin", 1)
        if nspin not in (1, 4):
            raise ValueError("Ground-state transitions require singlet or spinor excitons")
        if index(ncells) <= 0:
            raise ValueError("ncells must be positive")
        p = np.asarray(p)
        if p.ndim != 3:
            raise ValueError("Expected p[k, bra, ket]")
        M = np.zeros((1+self.size, 1+self.size), complex)
        excited = M[1:, 1:]
        for j, i, block in self.scattering(q, p):
            excited[self.slices[j], self.slices[i]] = block
        w = np.sqrt((2 if nspin == 1 else 1)*ncells*self.g.weights)
        for r, sl in zip(self.roots, self.slices):
            _, v, c, X = r.channels[0]
            if same_q(r.q, -np.asarray(q)):
                M[0, 1:][sl] = np.einsum("k,kvc,nkvc->n", w, p[r.partner, v, c], X)
            if same_q(r.q, q):
                M[1:, 0][sl] = np.einsum("k,mkvc,kcv->m", w, X.conj(), p[:, c, v])
        return M
