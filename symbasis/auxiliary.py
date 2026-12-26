"""Symmetry selection for three-centre RI vertices at fixed transfer Q."""
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from scipy import sparse
from scipy.linalg import block_diag

from pyabacus.ModuleBase import real_rotation
from ri.products import CoulombGrid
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
        rotations = {l: real_rotation(l, op.q) for l in set().union(*shells.values())}
        by_type = {it: block_diag(*(rotations[l] for l in ls)) for it, ls in shells.items()}
        yield replace(op, rotations=tuple(by_type[it] for it in species))


def _character(ref, rep, count):
    chi = np.zeros(count, complex)
    chi[ref.group.indices] = np.trace(rep, axis1=1, axis2=2)
    return chi


def _spectrum(operations, point):
    """Count auxiliary columns by character, before building any intertwiners."""
    ref, little = little_group(operations, point)
    trace = np.array([np.exp(-2j*np.pi*(op.row_shift @ point)) @ op.orbital_map.diagonal()
                      for op in little])
    for rep in ref.matrices:
        chi = _character(ref, rep, len(operations))
        copies = np.vdot(chi[ref.group.indices], trace)/len(little)
        m = round(copies.real)
        if m < 0 or abs(copies-m) > 1.e-6:
            raise ValueError("Nonintegral auxiliary multiplicity")
        if m:
            yield chi, m, rep.shape[-1]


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
        yield z, _character(ref, rep, len(operations)), d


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
        if q == opposite and np.iscomplexobj(raw):
            raw = raw.real.copy()
        if not plain.intersection(keys):
            # If only one sign is a representative, the other sign can
            # still be read by conjugation after switching Q.
            reduced = {t: _SchurMetric(channels[t]) for t in keys if t in channels}
            if (reduced and sum(m.nbytes for m in reduced.values()) < raw.nbytes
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


def _areas(blocks):
    return sum((i.stop-i.start)*(j.stop-j.start) for i, j in blocks)


def _panel_cost(i, j, a, b, left, right):
    """Complex multiply-adds for one partner, in the order used by _apply_blocks."""
    return left*b+right*i if i*b <= j*a else right*j+left*a


def _strip_sizes(i, j, a, b):
    entries = i*j+a*b
    panel = min(i*b, j*a)
    return max(1, (32 << 20)//(16*entries)), max(1, (32 << 20)//(16*(entries+panel)))


def _prefer_blocks(products, frames, selections, spectrum, reverse, same):
    """Compare work beyond the common raw vertices for a single partner.

    Charge the ordinary path for V times the smaller vertex. The block path
    rotates the local halves, folds V into the left projection, and applies
    sparse Z on the right. Count both orientations of a distinct reverse.
    """
    if not selections:
        return True
    i, j, a, b = (len(f.z) for f in frames)
    n = products.naux
    plain = n*min(i*j, a*b) + _panel_cost(i, j, a, b, i*j, a*b)
    if reverse:
        plain += _panel_cost(j, i, b, a, i*j, a*b)
    local = sum(h.shape[1]*h.shape[2] for h in products.half)
    rows, width = _strip_sizes(i, j, a, b)
    passes = 1
    if rows < n:
        # With no full vertex in the workspace each strip rereads the halves.
        passes = 0
        for number, _, _ in selections:
            _, m, d = spectrum[number]
            passes += d*((m+width-1)//width)
    blocks = passes*local*(i*i+j*j+(0 if same else a*a+b*b))
    blocks += (passes-1)*2*local*(i*j+a*b)
    for number, hh, ee in selections:
        left, right = _areas(hh), _areas(ee)
        if same:
            # The density and output are diagonal in their representation labels.
            cost = sum((r.stop-r.start)*(s.stop-s.start)*(r.stop-r.start+s.stop-s.start)
                       for r, s in hh)*(1+int(reverse))
        else:
            cost = _panel_cost(i, j, a, b, left, right)
            if reverse:
                cost += _panel_cost(j, i, b, a, left, right)
        _, m, d = spectrum[number]
        blocks += m*d*(n*left+right+n+cost)
    # Small scattered GEMMs and additional gathers need headroom over a
    # single dense strip. This heuristic affects scheduling only.
    return blocks < .8*n*plain


class AuxiliaryExchange(FactorizedExchange):
    """Select the strip or symmetry-block algorithm per pair and orientation."""

    def __init__(self, products, operations, partner, holes, electrons, scale, comm, *, max_bytes,
                 coupled=False):
        super().__init__(products, operations, partner, holes, electrons, scale, comm)
        aux_ops = tuple(_auxiliary_operations(operations, products))
        targets = np.array([op.targets for op in operations])
        self.stabilizers = targets == np.arange(len(partner))
        self.frames, self.channels, self.plans = {}, {}, {}
        points = {}
        for k, idx in enumerate(products.indices):
            if np.count_nonzero(self.stabilizers[:, k]) == 1:
                continue
            point = idx/products.mesh
            point -= np.floor(point+.5)
            for window in (holes, electrons):
                key = self._key(k, window)
                if key not in self.frames:
                    self.frames[key] = _Bands.build(operations, point, products.coeff[k, :, window])
            points[tuple(idx % products.mesh)] = point

        windows = [(holes, electrons)]
        if coupled:
            windows.append((electrons, holes))
        active, plain, spectra = self._plan_pairs(operations, aux_ops, points, windows)
        for q in sorted(active):
            channels = _Channel.build(aux_ops, points[q], products.vq[q])
            if len(channels) != len(spectra[q]) or any(
                    c.z.shape[1] != m*d or c.dimension != d or not np.allclose(c.character, chi)
                    for c, (chi, m, d) in zip(channels, spectra[q])):
                raise ValueError("Auxiliary basis disagrees with the planned representation")
            self.channels[q] = channels
        metrics = (_compact_metrics(products.vq, self.channels, plain) if self.channels
                   else products.vq)
        transforms = sum(c.nbytes for cs in self.channels.values() for c in cs if c.metric is None)
        frames_bytes = sum(f.z.nbytes+f.characters.nbytes for f in self.frames.values())
        self.nbytes += frames_bytes + transforms + metrics.nbytes - products.vq.nbytes
        if self.nbytes > max_bytes:
            raise MemoryError("RI symmetry blocks exceed symmetry_memory_mib")
        products.vq = metrics

    def _plan_pairs(self, operations, aux_ops, points, windows):
        """Plan the same orbits on all ranks before assigning any auxiliary cache."""
        spectra = {}
        plain, used, active = set(), set(), set()
        for k, l, _, reverse in pair_orbits(operations):
            order = np.count_nonzero(self.stabilizers[:, k] & self.stabilizers[:, l])
            q = self.products.transfer(k, l)
            if order == 1:
                plain.add(q)
                continue
            if q not in spectra:
                spectra[q] = list(_spectrum(aux_ops, points[q]))
            for dest, src in product(windows, repeat=2):
                keys = self._keys(k, l, dest, src)
                frames = tuple(self.frames[key] for key in keys)
                i, j, a, b = frames
                same = i is a and j is b
                selected = []
                for number, (chi, _, _) in enumerate(spectra[q]):
                    hh = i.allowed(j, chi, order)
                    ee = hh if same else a.allowed(b, chi, order)
                    if hh and ee:
                        selected.append((number, hh, ee))
                if _prefer_blocks(self.products, frames, selected, spectra[q], reverse, same):
                    self.plans[keys] = selected
                    if selected:
                        active.add(q)
                        used.update(keys)
                else:
                    plain.add(q)
        self.frames = {k: f for k, f in self.frames.items() if k in used}
        return active, plain, spectra

    def _key(self, k, window):
        return k, window.indices(self.products.coeff.shape[2])

    def _keys(self, k, l, dest, src):
        return (self._key(k, dest[0]), self._key(l, src[0]),
                self._key(self.partner[k], dest[1]), self._key(self.partner[l], src[1]))

    def _add_pair(self, k, l, dest, src, x, y, weight, reverse):
        keys = self._keys(k, l, dest, src)
        selections = self.plans.get(keys)
        if selections is None:
            return super()._add_pair(k, l, dest, src, x, y, weight, reverse)
        if not selections:
            return
        p = self.products
        K, L = self.partner[[k, l]]
        i, j, a, b = (self.frames[key] for key in keys)
        # The pair coordinate is (initial,final), i.e. the transpose of P.
        x = j.z.T @ x @ b.z.conj()
        out = np.zeros_like(y)
        if reverse is not None:
            u = i.z.T @ reverse[0] @ a.z.conj()
            back = np.zeros_like(x)
        rows, width = _strip_sizes(len(i.z), len(j.z), len(a.z), len(b.z))
        left = _Vertex(p, k, l, dest[0], src[0], i, j, rows)
        same = i is a and j is b
        right = left if same else _Vertex(p, K, L, dest[1], src[1], a, b, rows)
        transfer = p.transfer(k, l)
        channels = self.channels[transfer]
        dense = p.vq[transfer] if channels[0].metric is None else None
        for number, hh, ee in selections:
            channel = channels[number]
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
