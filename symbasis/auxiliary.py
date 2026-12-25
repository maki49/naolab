"""Symmetry selection for three-centre RI vertices at fixed transfer Q."""
from dataclasses import dataclass, replace

import numpy as np
from scipy import sparse
from scipy.linalg import block_diag

from ao.harmonics import rotation
from ao.products import CoulombGrid
from .basis import intertwiners
from .factorized import FactorizedExchange, add_factors
from .group import little_group, pair_orbits


def _auxiliary_operations(operations, products):
    """Lift atom permutations and cell phases to the actual post-PCA shells."""
    labels = products.auxiliary
    if labels is None:
        raise RuntimeError("ri-aux requires pyabacus-int with RIIntegrator.auxiliary_indices")
    if len(labels) != len(products.aux):
        raise ValueError("Auxiliary atom count differs from the primitive RI layout")
    shells = {}
    for rows, sl in zip(labels, products.aux):
        if len(rows) != sl.stop-sl.start or not len(rows):
            raise ValueError("Auxiliary labels do not match the RI tensor axes")
        it = rows[0, 0]
        angular = []
        expected = []
        for _, l, n, m in rows:
            if m == 0:
                angular.append(l)
                expected.extend((it, l, n, (s+1)//2 if s % 2 else -s//2) for s in range(2*l+1))
        if not np.array_equal(expected, rows) or shells.setdefault(it, angular) != angular:
            raise ValueError("Incomplete or inconsistent auxiliary shells")
    species = [rows[0, 0] for rows in labels]
    for op in operations:
        if any(species[i] != species[j] for i, j in enumerate(op.perm)):
            raise ValueError("Operation mixes auxiliary species")
        rotations = {l: rotation(l, op.q) for l in set().union(*shells.values())}
        by_type = {it: block_diag(*(rotations[l] for l in ls)) for it, ls in shells.items()}
        yield replace(op, rotations=tuple(by_type[it] for it in species))


def _blocks(operations, point, frame=None):
    """Decompose a closed band window or the auxiliary coefficient space.

    Characters use the caller's Seitz representatives and vanish outside the
    little group. Each basis has columns ordered by partner, then by copy.
    """
    ref, little = little_group(operations, point)
    if frame is None:
        actions = np.array([np.exp(-2j*np.pi*(op.row_shift @ point))[:, None]
                            * op.orbital_map.toarray() for op in little])
    else:
        # On a closed window any left inverse gives the same representation,
        # also for a rectangular S-orthonormal KS frame.
        lifted = np.array([op.transform(frame[None], point, matrix=False)[0] for op in little])
        actions = np.linalg.pinv(frame) @ lifted
        if not np.allclose(frame @ actions, lifted, atol=2.e-6, rtol=0.):
            raise ValueError("RI band window is not closed under its little group")
    for rep in ref.matrices:
        d = rep.shape[-1]
        basis = intertwiners((actions,), rep)
        if not basis.shape[1]:
            continue
        z = sparse.hstack([basis[a::d] for a in range(d)], format="csr")
        chi = np.zeros(len(operations), complex)
        chi[ref.group.indices] = np.trace(rep, axis1=1, axis2=2)
        yield z, chi, d


@dataclass
class _Bands:
    z: np.ndarray
    slices: tuple
    characters: np.ndarray

    @classmethod
    def build(cls, operations, point, frame):
        blocks = list(_blocks(operations, point, frame))
        z = np.column_stack([b.toarray() for b, _, _ in blocks])
        n = frame.shape[1]
        if z.shape != (n, n) or not np.allclose(z.conj().T @ z, np.eye(n), atol=2.e-6, rtol=0.):
            raise ValueError("Incomplete RI orbital decomposition")
        offsets = np.cumsum([0]+[b.shape[1] for b, _, _ in blocks])
        slices = tuple(slice(i, j) for i, j in zip(offsets, offsets[1:]))
        return cls(z, slices, np.array([c for _, c, _ in blocks]))

    def allowed(self, other, character, order):
        # The zero-extended characters restrict the sum to H = G_k intersect G_l.
        ranks = (self.characters.conj()*character.conj()) @ other.characters.T / order
        count = ranks.real.round().astype(int)
        if np.any(count < 0) or not np.allclose(ranks, count, atol=1.e-6, rtol=0.):
            raise ValueError("Nonintegral three-centre multiplicity on the pair stabilizer")
        return [(self.slices[i], other.slices[j]) for i, j in zip(*np.nonzero(count))]


@dataclass
class _Channel:
    z: sparse.csr_matrix
    character: np.ndarray
    dimension: int
    metric: np.ndarray | None

    @classmethod
    def build(cls, operations, point, v):
        """V_tau acts only on copies. Check the discarded couplings before use."""
        channels = []
        for z, chi, d in _blocks(operations, point):
            m = z.shape[1]//d
            vz = (z.T @ v.T).T
            projected = (z.conj().T @ vz).reshape(d, m, d, m)
            metric = np.einsum("aiaj->ij", projected)/d
            if not np.allclose(vz, z @ np.kron(np.eye(d), metric), atol=2.e-7, rtol=2.e-7):
                raise ValueError("RI Coulomb matrix breaks auxiliary symmetry")
            channels.append(cls(z, chi, d, metric))
        full = sparse.hstack([c.z for c in channels], format="csr")
        err = full.getH() @ full - sparse.eye(full.shape[1])
        if full.shape != v.shape or np.max(abs(err.data), initial=0.) > 1.e-8:
            raise ValueError("Incomplete auxiliary irrep decomposition")
        return channels

    @property
    def nbytes(self):
        return (self.z.data.nbytes + self.z.indices.nbytes + self.z.indptr.nbytes
                + self.character.nbytes + (0 if self.metric is None else self.metric.nbytes))

    def strips(self, width, dense=None):
        """Return Z V_tau and Z for a common strip of auxiliary partners."""
        m = self.z.shape[1]//self.dimension
        for a in range(self.dimension):
            z = self.z[:, a*m:(a+1)*m]
            for start in range(0, m, width):
                sl = slice(start, start+width)
                plain = z[:, sl]
                # V Z = Z V_tau. With a dense metric multiply only the strip
                # being used, without storing a second copy in the irrep gauge.
                weighted = ((plain.T @ dense.T).T if self.metric is None
                            else z @ self.metric[:, sl])
                yield weighted, plain


@dataclass
class _SchurMetric:
    channels: list

    @property
    def nbytes(self):
        return sum(c.nbytes for c in self.channels)

    def toarray(self):
        """Lift the blocks to the common gauge for another Q or a plain RI call."""
        n = self.channels[0].z.shape[0]
        v = np.zeros((n, n), complex)
        for channel in self.channels:
            for weighted, z in channel.strips(n):
                v += (z.conj() @ weighted.T).T
        return v


def _compact_metrics(grid, channels, plain):
    """Keep Schur blocks only when smaller and reversible across Q.

    Use the native gauge for mixed transfers or if thresholded integrals
    have small symmetry errors which would be lost by Schur projection.
    """
    blocks = {}
    for q in np.ndindex(*grid.mesh):
        opposite = tuple(-np.asarray(q) % grid.mesh)
        if q > opposite:
            continue
        keys = (q,) if q == opposite else (q, opposite)
        raw = grid[q]
        if q == opposite:
            raw = raw.real
        if all(t in channels and t not in plain for t in keys):
            reduced = {t: _SchurMetric(channels[t]) for t in keys}
            if (sum(m.nbytes for m in reduced.values()) < raw.nbytes
                    and all(np.allclose(m.toarray(), grid[t], atol=1.e-13, rtol=1.e-13)
                            for t, m in reduced.items())):
                blocks.update(reduced)
                continue
        blocks[q] = raw
        for t in keys:
            for channel in channels.get(t, ()):
                channel.metric = None
    return CoulombGrid(grid.mesh, blocks)


class _Vertex:
    """Rotate the small local halves once per pair, then select allowed blocks."""

    def __init__(self, products, k, l, h, j, a, b, width):
        self.products, self.args = products, (k, l, h, j)
        self.rotations = a.z, b.z
        self.width = width
        self.cached = self._rows() if width >= products.naux else None

    def _rows(self, rows=None):
        raw = self.products.vertex(*self.args, rows=rows, rotations=self.rotations)
        a, b = self.rotations
        return raw.reshape(-1, len(a), len(b))

    def project(self, z, allowed):
        # Keep the current strip across all allowed band blocks, including
        # off-diagonal metric tiles when V has already been folded into z.
        if self.cached is not None:
            adj = z.conj().T
            for i, j in allowed:
                block = self.cached[:, i, j]
                data = adj @ block.reshape(len(block), -1)
                yield i, j, data.reshape(-1, *block.shape[1:])
            return
        out = [(i, j, np.zeros((z.shape[1], i.stop-i.start, j.stop-j.start), complex))
               for i, j in allowed]
        for start in range(0, self.products.naux, self.width):
            rows = slice(start, min(start+self.width, self.products.naux))
            adj = z[rows].conj().T
            raw = self._rows(rows)
            for i, j, data in out:
                data += (adj @ raw[:, i, j].reshape(len(raw), -1)).reshape(data.shape)
        yield from out


def _apply_blocks(left, right, x, y, weight):
    """Accumulate sum_p L_p X R_p^T without a Cartesian product of blocks.

    Each strip uses one panel T[p,i,b] per partner. Sum over all j before
    traversing the right blocks, even when several output a share the same b.
    Transposing the whole product exchanges the two possible contraction orders.
    """
    if y.shape[2]*x.shape[1] < y.shape[1]*x.shape[2]:
        left, right = right, left
        x, y = x.swapaxes(1, 2), y.swapaxes(1, 2)
    for u, v in zip(x, y):
        panel = np.zeros((len(left[0][2]), len(v), u.shape[1]), complex)
        for i, j, l in left:
            panel[:, i] += l @ u[j]
        for a, b, r in right:
            v[:, a] += weight*(panel[:, :, b] @ r.swapaxes(1, 2)).sum(axis=0)


def _adjoint(blocks):
    return [(j, i, v.conj().swapaxes(1, 2)) for i, j, v in blocks]


class AuxiliaryExchange(FactorizedExchange):
    """Select auxiliary channels for both vertices of each ordered pair."""

    def __init__(self, products, operations, partner, holes, electrons, scale, comm, *, max_bytes):
        super().__init__(products, operations, partner, holes, electrons, scale, comm)
        aux_ops = tuple(_auxiliary_operations(operations, products))
        targets = np.array([op.targets for op in operations])
        self.stabilizers = targets == np.arange(len(partner))
        self.frames, self.channels = {}, {}
        # Build in the same order on all ranks, independent of pair ownership.
        frames_bytes = 0
        for k, idx in enumerate(products.indices):
            # k, l, k+Q, l+Q and l-k must all be fixed by a nontrivial
            # common stabilizer for a selection rule to eliminate anything.
            if np.count_nonzero(self.stabilizers[:, k]) == 1:
                continue
            point = idx/products.mesh
            point -= np.floor(point+.5)
            for window in (holes, electrons):
                key = k, window.indices(products.coeff.shape[2])
                if key not in self.frames:
                    frame = _Bands.build(operations, point, products.coeff[k, :, window])
                    self.frames[key] = frame
                    frames_bytes += frame.z.nbytes + frame.characters.nbytes
            transfer = tuple(idx % products.mesh)
            channels = _Channel.build(aux_ops, point, products.vq[transfer])
            self.channels[transfer] = channels
        plain = {products.transfer(k, l) for k, l, _, _ in pair_orbits(operations)
                 if np.count_nonzero(self.stabilizers[:, k] & self.stabilizers[:, l]) == 1}
        metrics = _compact_metrics(products.vq, self.channels, plain)
        transforms = sum(c.nbytes for cs in self.channels.values() for c in cs if c.metric is None)
        self.nbytes += frames_bytes + transforms + metrics.nbytes - products.vq.nbytes
        if self.nbytes > max_bytes:
            raise MemoryError("RI symmetry blocks exceed symmetry_memory_mib")
        products.vq = metrics

    def _frame(self, k, window):
        return self.frames[k, window.indices(self.products.coeff.shape[2])]

    def _add_pair(self, k, l, dest, src, x, y, weight, reverse):
        order = np.count_nonzero(self.stabilizers[:, k] & self.stabilizers[:, l])
        if order == 1:
            return super()._add_pair(k, l, dest, src, x, y, weight, reverse)
        p = self.products
        K, L = self.partner[[k, l]]
        i, a = self._frame(k, dest[0]), self._frame(K, dest[1])
        j, b = self._frame(l, src[0]), self._frame(L, src[1])
        # The pair coordinate is (initial,final), i.e. the transpose of P.
        x = j.z.T @ x @ b.z.conj()
        out = np.zeros_like(y)
        if reverse is not None:
            u = i.z.T @ reverse[0] @ a.z.conj()
            back = np.zeros_like(x)
        entries = len(i.z)*len(j.z)+len(a.z)*len(b.z)
        panel = min(len(i.z)*len(b.z), len(j.z)*len(a.z))
        rows = max(1, (32 << 20)//(16*entries))
        width = max(1, (32 << 20)//(16*(entries+panel)))
        left = _Vertex(p, k, l, dest[0], src[0], i, j, rows)
        same = k == K and l == L and dest[0] == dest[1] and src[0] == src[1]
        right = left if same else _Vertex(p, K, L, dest[1], src[1], a, b, rows)
        transfer = p.transfer(k, l)
        channels = self.channels[transfer]
        dense = p.vq[transfer] if channels[0].metric is None else None
        for channel in channels:
            hh = i.allowed(j, channel.character, order)
            ee = hh if same else a.allowed(b, channel.character, order)
            if not hh or not ee:
                continue
            for weighted, plain in channel.strips(width, dense):
                ls = [(r, s, v.conj()) for r, s, v in left.project(weighted, hh)]
                rs = right.project(plain, ee)
                if same:
                    # A scalar density couples only matching diagonal blocks.
                    for (r, s, lv), (_, _, rv) in zip(ls, rs):
                        adj = None if reverse is None else (u[:, r, r], back[:, s, s])
                        add_factors(lv, rv, x[:, s, s], out[:, r, r], weight, adj)
                else:
                    rs = list(rs)
                    _apply_blocks(ls, rs, x, out, weight)
                    if reverse is not None:
                        _apply_blocks(_adjoint(ls), _adjoint(rs), u, back, weight)
        y += i.z.conj() @ out @ a.z.T
        if reverse is not None:
            reverse[1][:] += j.z.conj() @ back @ b.z.T
