"""Mesh-preserving space-group operations and Bloch orbital transport."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import sparse
from scipy.linalg import block_diag
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pyabacus.ModuleBase import real_rotation


def atom_rotations(shells, species, q):
    """Lift a Cartesian rotation to ordered AO or RI shells, once per species.

    shells[it] lists one angular momentum per radial channel, including repeats.
    """
    rotations = {l: real_rotation(l, q) for l in set().union(*shells.values())}
    by_type = {it: block_diag(*(rotations[l] for l in ls)) for it, ls in shells.items()}
    return tuple(by_type[it] for it in species)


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
    flip: bool
    spinor: bool
    targets: np.ndarray     # Source k index -> target k index

    @cached_property
    def axial(self):
        return np.sign(np.linalg.det(self.q))*self.q

    @cached_property
    def spin(self):
        """SU(2) lift followed on the right by i sigma_y for time reversal."""
        x, y, z, w = Rotation.from_matrix(self.axial).as_quat()
        u = np.array([[w-1j*z, -y-1j*x], [y-1j*x, w+1j*z]])
        return u @ np.array([[0, 1], [-1, 0]]) if self.anti else u

    def channels(self, data):
        return data[::-1] if self.flip else data

    def field_map(self, n):
        transform = np.eye(n)
        if self.spinor:
            transform[1:, 1:] = -self.axial if self.anti else self.axial
        return self.channels(transform)

    @cached_property
    def orbital_map(self):
        offsets = np.cumsum([0]+[len(x) for x in self.rotations])
        order = np.concatenate([np.arange(offsets[i], offsets[i+1]) for i in np.argsort(self.perm)])
        result = sparse.block_diag(self.rotations, format="csr")[order]
        # Dense atom blocks have exact zeros between different radial shells.
        result.eliminate_zeros()
        return result

    @cached_property
    def row_shift(self):
        return np.repeat(self.shift[np.argsort(self.perm)], [len(x) for x in self.rotations], axis=0)

    def transform(self, data, target, *, matrix):
        # Cell-phase Bloch sum. The phase uses the target k, even for conjugation.
        phase = np.exp(-2j*np.pi*(self.row_shift @ target))[:, None]

        def apply(a):
            if not self.spinor:
                return phase*(self.orbital_map @ a)
            pair = np.stack([phase*(self.orbital_map @ b) for b in np.split(a, 2)])
            return (self.spin @ pair.reshape(2, -1)).reshape(a.shape)

        data = self.channels(data)
        value = np.stack([apply(a) for a in (data.conj() if self.anti else data)])
        if matrix:
            value = np.stack([apply(a.conj().T).conj().T for a in value])
        return value


def mesh_action(mesh, w, t):
    """Return the integer grid rotation and shift, or None if no permutation exists."""
    mesh = np.asarray(mesh)
    scaled = mesh[:, None]*w
    shift = mesh*t
    if np.any(scaled % mesh) or np.max(abs(shift-np.rint(shift))) > 1.e-7:
        return None
    return (scaled//mesh).astype(int, copy=False), np.rint(shift).astype(int)


def mesh_operations(g, basis, candidates, tol):
    """Intersect the crystal group with the weighted k mesh and the FFT mesh."""
    frac = g.sites @ np.linalg.inv(g.lattice)
    sites, points = _tree(frac), _tree(g.k)
    species = np.asarray(g.species)
    shells = {it: [l for _, l, _, m in basis.orbital_indices(it) if m == 0] for it in set(species)}
    mesh = np.array(g.mesh)
    rotations = {}
    spinor = getattr(g, "spinor", False)
    for w, t, anti, flip in candidates:
        if mesh_action(mesh, w, t) is None:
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
        if spinor and not g.noncolin and np.linalg.norm(q[:2, 2]) > tol:
            continue
        key = w.tobytes()
        if key not in rotations:
            rotations[key] = atom_rotations(shells, species, q)
        yield Operation(w, t, q, perm, shift, rotations[key], anti, flip, spinor, indices)


def collinear_candidates(cell, moments, nupdown, tol):
    """Spatial operations with spin exchange and independent complex conjugation."""
    import spglib

    group = spglib.get_magnetic_symmetry((*cell, moments), is_axial=False, with_time_reversal=True,
                                        symprec=tol, mag_symprec=tol)
    if group is None:
        raise ValueError("spglib could not determine the collinear magnetic group")
    allow_swap = not nupdown and np.max(abs(moments)) >= tol
    for w, t, reverse in zip(group["rotations"], group["translations"], group["time_reversals"]):
        if not reverse or allow_swap:
            # Each of the two collinear Hamiltonians is real in real space.
            for anti in (False, True):
                yield w, t, anti, bool(reverse)


def scalar_operations(g, tol=1.e-6):
    """Unitary spatial operations for a scalar crystal, without time reversal."""
    import spglib

    frac = g.sites @ np.linalg.inv(g.lattice)
    cell = (g.lattice, frac, np.asarray(g.species)+1)
    group = spglib.get_symmetry(cell, symprec=tol)
    if group is None:
        raise ValueError("spglib could not determine the space group")
    candidates = ((w, t, False, False) for w, t in zip(group["rotations"], group["translations"]))
    return mesh_operations(g, g.basis, candidates, tol)


def little_group(operations, momentum):
    """Keep small irreps and their Seitz operations in exactly the same order."""
    from stateid.symmetry import spgrep_irreps

    ops = tuple(op for op in operations if not op.anti)
    ref = spgrep_irreps([op.w for op in ops], [op.t for op in ops], momentum, bloch_phase=1)
    return ref, tuple(ops[i] for i in ref.group.indices)


def stars(operations):
    """Yield the representative, members, coset moves and stabilizer indices."""
    destinations = np.array([op.targets for op in operations])
    visited = set()
    for r, images in enumerate(destinations.T):
        if r not in visited:
            members, moves = np.unique(images, return_index=True)
            visited.update(members)
            yield r, members, moves, np.flatnonzero(images == r)


def orbital_map(op, k):
    """AO map on the ordered source mesh, including the target-k cell phases."""
    phase = np.exp(-2j*np.pi*(k[op.targets] @ op.row_shift.T))
    return phase[:, :, None]*op.orbital_map.toarray()


def image_q(op, q):
    return np.linalg.solve(op.w.T, q)


def displacement(op, q):
    """Map polar displacements from q to W^-T q, using cell phases only."""
    phases = np.exp(-2j*np.pi*(op.shift @ image_q(op, q)))
    return np.kron(np.diag(phases)[np.argsort(op.perm)], op.q)


def pair_orbits(operations):
    """Yield k, l, orbit size and whether to add a distinct Hermitian reverse.

    The same operation moves both k points. The reverse of an ordered
    pair sometimes belongs to this very orbit, so count it only once.
    """
    yield from permutation_pairs(np.array([op.targets for op in operations]))


def permutation_pairs(targets):
    """Pair orbits for a group of permutations on a common index set."""
    nk = targets.shape[1]
    seen = np.zeros((nk, nk), bool)
    for k, l in np.ndindex(nk, nk):
        if seen[k, l]:
            continue
        left, right = targets[:, k], targets[:, l]
        size = len(set(zip(left, right)))
        seen[left, right] = True
        reverse = not seen[l, k]
        seen[right, left] = True
        yield k, l, size, reverse


def directed_pairs(orbits):
    """Visit both orientations when their directed orbits are distinct."""
    for k, l, count, reverse in orbits:
        yield k, l, count
        if reverse:
            yield l, k, count


def project_forces(operations, forces):
    """Average polar vectors over a group preserving their scalar energy."""
    result = np.zeros_like(forces)
    for op in operations:
        result[op.perm] += forces @ op.q.T
    return result/len(operations)
