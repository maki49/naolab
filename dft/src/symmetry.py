"""Mesh-preserving space-group operations for LCAO self-consistency."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from ao.harmonics import atom_rotations


def _operations(g, mode, fractional, tol):
    if g.nspin != 1:
        raise ValueError("Symmetry reduction requires a scalar calculation")
    if mode == 0:
        spatial = [(np.eye(3, dtype=int), np.zeros(3))]
    else:
        import spglib

        group = spglib.get_symmetry((g.lattice, fractional, np.asarray(g.species)+1), symprec=tol)
        if group is None:
            raise ValueError("spglib could not determine the space group")
        spatial = zip(group["rotations"], group["translations"])
    for w, t in spatial:
        for anti in (False, True):
            yield w, t, anti


def _permutation(tree, points, tol):
    distance, index = tree.query(points % 1.)
    if distance.max() <= tol and len(np.unique(index)) == len(index):
        return index
    return None


def _tree(points):
    return cKDTree((points % 1.) % 1., boxsize=1.)


@dataclass
class Operation:
    w: np.ndarray           # Direct fractional coordinates, column convention
    t: np.ndarray
    q: np.ndarray           # Cartesian polar-vector rotation
    perm: np.ndarray        # Source atom -> target atom
    shift: np.ndarray       # W tau_i + t = tau_perm(i) + shift_i
    rotations: tuple        # Real AO rotation on each atom
    anti: bool
    targets: np.ndarray     # Source k index -> target k index

    @cached_property
    def orbital_map(self):
        offsets = np.cumsum([0]+[len(x) for x in self.rotations])
        order = np.concatenate([np.arange(offsets[i], offsets[i+1]) for i in np.argsort(self.perm)])
        return sparse.block_diag(self.rotations, format="csr")[order]

    @cached_property
    def row_shift(self):
        return np.repeat(self.shift[np.argsort(self.perm)], [len(x) for x in self.rotations], axis=0)

    def transform(self, data, target, *, matrix):
        # Cell-phase Bloch sum. The phase uses the target k, even for conjugation.
        phase = np.exp(-2j*np.pi*(self.row_shift @ target))[:, None]
        def apply(a):
            return phase*(self.orbital_map @ a)
        value = np.stack([apply(a) for a in (data.conj() if self.anti else data)])
        if matrix:
            value = np.stack([apply(a.conj().T).conj().T for a in value])
        return value


def _compatible(g, basis, mode, tol):
    """Intersect the crystal group with the weighted k mesh and the FFT mesh."""
    frac = g.sites @ np.linalg.inv(g.lattice)
    sites, points = _tree(frac), _tree(g.k)
    species = np.asarray(g.species)
    mesh = np.array(g.mesh)
    rotations = {}
    for w, t, anti in _operations(g, mode, frac, tol):
        if np.any((mesh[:, None]*w) % mesh) or np.max(abs(t*mesh-np.rint(t*mesh))) > 1.e-7:
            continue
        image = (-1 if anti else 1)*g.k @ np.linalg.inv(w)
        indices = _permutation(points, image, 1.e-8)
        if indices is None or not np.allclose(g.weights[indices], g.weights, atol=1.e-12, rtol=0):
            continue
        moved = frac @ w.T+t
        perm = _permutation(sites, moved, tol*np.linalg.norm(np.linalg.inv(g.lattice)))
        if perm is None or np.any(species[perm] != species):
            raise ValueError("Ambiguous symmetry mapping of atomic sites")
        shift = np.rint(moved-frac[perm]).astype(int)
        q = g.lattice.T @ w @ np.linalg.inv(g.lattice.T)
        key = w.tobytes()
        if key not in rotations:
            rotations[key] = atom_rotations(basis, g.species, q)
        yield Operation(w, t, q, perm, shift, rotations[key], anti, indices)


class _GridMap:
    """One-to-one routing of local input grid points to target x slabs."""
    def __init__(self, domain, op):
        mesh = np.asarray(domain.mesh)
        sx = domain.real_slice[0]
        start, stop = np.array([sx.start, sx.stop])*np.prod(mesh[1:])
        xyz = np.array(np.unravel_index(np.arange(start, stop), mesh))
        linear = (mesh[:, None]*op.w)//mesh
        shift = np.rint(op.t*mesh).astype(int)
        dest = (linear @ xyz + shift[:, None]) % mesh[:, None]
        index = np.ravel_multi_index(dest, mesh)
        self.comm = domain.comm
        if self.comm is not None:
            owner = np.searchsorted([s.stop for s in domain.x], dest[0], side="right")
            self.order = np.argsort(owner, kind="stable")
            self.send = np.bincount(owner, minlength=domain.size).tolist()
            self.recv = self.comm.alltoall(self.send)
            index = self.route(index)-start
        self.index = index

    def route(self, values):
        if self.comm is None:
            return values
        from mpi4py import MPI

        buf = np.empty_like(values)
        dtype = MPI.INT64_T if values.dtype == np.int64 else MPI.DOUBLE
        self.comm.Alltoallv([values[self.order], self.send, dtype], [buf, self.recv, dtype])
        return buf


class Symmetry:
    """Representatives for solves, original ordering for returned states and EXX."""
    def __init__(self, g, basis, domain, mode, tol=1.e-6):
        if mode not in (0, 1):
            raise ValueError("Choose symmetry -1 (off), 0 (time reversal) or 1 (space group)")
        self.k, self.weights = g.k, g.weights
        self.domain = domain
        self.ops = list(_compatible(g, basis, mode, tol))
        if not self.ops:
            raise ValueError("No identity permutation. Check for duplicate k points modulo G")
        # Representatives retain the diagonalizer's gauge.
        self.owner = np.full(len(self.k), -1)
        self.images = [None]*len(self.k)
        reps = []
        for i in range(len(self.k)):
            if self.owner[i] >= 0:
                continue
            for op in self.ops:
                target = op.targets[i]
                if self.owner[target] not in (-1, len(reps)):
                    raise ValueError("Inconsistent symmetry stars. Check mesh precision")
                self.owner[target] = len(reps)
                if i != target and self.images[target] is None:
                    self.images[target] = op
            reps.append(i)
        self.reps = np.array(reps)
        self.star_weights = np.bincount(self.owner, self.weights)
        self.maps = {}

    def fields(self, rho):
        """Project representative-weighted charge onto invariant real-grid fields."""
        flat = np.ascontiguousarray(rho).reshape(len(rho), -1)
        out = np.zeros_like(flat)
        # All ranks make the same caching decision, including uneven slabs.
        cache = np.prod(self.domain.mesh)*len(self.ops)*8 <= self.domain.size*(128 << 20)
        spatial = {(op.w.tobytes(), op.t.tobytes()): op for op in self.ops}
        for key, op in spatial.items():
            if np.array_equal(op.w, np.eye(3)) and not np.any(op.t):
                out += flat
                continue
            route = self.maps.get(key)
            if route is None:
                route = _GridMap(self.domain, op)
                if cache:
                    self.maps[key] = route
            for source, dest in zip(flat, out):
                dest[route.index] += route.route(source)
        return (out/len(spatial)).reshape(rho.shape)

    def forces(self, forces):
        out = np.zeros_like(forces)
        for op in self.ops:
            out[op.perm] += forces @ op.q.T
        return out/len(self.ops)

    def bands(self, data, *, coefficients=False):
        """Use one operation per image to retain orthonormal eigenvectors."""
        out = data[:, self.owner].astype(complex if coefficients else data.dtype, copy=False)
        if coefficients:
            for j, op in enumerate(self.images):
                if op is not None:
                    out[:, j] = op.transform(data[:, self.owner[j]], self.k[j], matrix=False)
        return out

    def matrices(self, data):
        """Average over all images, including the little group at each k."""
        data = np.asarray(data)
        out = np.zeros((len(data), len(self.k), *data.shape[2:]), complex)
        # Factor the group average into a little-group projection at the
        # representative and one coset representative per remaining image.
        for i, j in enumerate(self.reps):
            little = [op for op in self.ops if op.targets[j] == j]
            for op in little:
                out[:, j] += op.transform(data[:, i], self.k[j], matrix=True)
            out[:, j] /= len(little)
        for j, op in enumerate(self.images):
            if op is not None:
                source = self.reps[self.owner[j]]
                out[:, j] = op.transform(out[:, source], self.k[j], matrix=True)
        return out
