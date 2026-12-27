"""Primitive-cell q stars, Cartesian displacement orbits and band-gauge restoration."""
from dataclasses import dataclass

import numpy as np

from periodic.mesh import same_q
from symbasis.bonds import periodic_rotation
from symbasis.group import orbital_map, scalar_operations


def _same(q, p):
    return same_q(q, p, tol=1e-8)


def image_q(op, q):
    return np.linalg.solve(op.w.T, q)


def displacement(op, q):
    """Map polar displacements from q to W^-T q, using cell phases only."""
    phases = np.exp(-2j*np.pi*(op.shift @ image_q(op, q)))
    return np.kron(np.diag(phases)[np.argsort(op.perm)], op.q)


@dataclass
class CellOperation:
    """An operation preserving a displacement line in the folded cell."""
    primitive: object
    character: complex
    translation: np.ndarray
    w: np.ndarray
    perm: np.ndarray
    shift: np.ndarray


def cell_operations(wave, cell, atom, axis, period=None):
    """Actions preserving a single perturbation up to a phase in this cell layout."""
    repeat = cell.repeat
    for op in wave.little_group:
        if op.perm[atom] != atom or abs(abs(op.q[axis, axis])-1) > 1e-10:
            continue
        # A diagonal commensurate supercell can be larger than the primitive
        # translation kernel of q. Require a genuine automorphism of both tori.
        w = periodic_rotation(op.w, repeat)
        if w is None or (period is not None and periodic_rotation(w, period) is None):
            continue
        moved = (cell.cells @ op.w.T)[:, None, :] + op.shift
        for translation in cell.cells:
            phase = np.exp(-2j*np.pi*(wave.q @ (op.shift[atom]+translation)))
            if abs(phase.imag) < 1e-8:
                phase = np.sign(phase.real)
            character = np.sign(op.q[axis, axis])*phase
            xyz = moved + translation
            images = np.ravel_multi_index(np.moveaxis(xyz % repeat, -1, 0), repeat)
            perm = (images*len(op.perm) + op.perm).ravel()
            yield CellOperation(op, character, translation, w, perm, (xyz//repeat).reshape(-1, 3))


def _operations(g):
    if g.nspin != 1:
        raise ValueError("Spatial DFPT reduction requires nspin=1")
    # Use the SCF intersection of the crystal, k and FFT groups. Include
    # fractional translations, but no antiunitary operations in a q star.
    for op in scalar_operations(g):
        u = orbital_map(op, g.k)
        if not np.allclose(u @ g.p @ u.conj().swapaxes(-1, -2), g.p[op.targets],
                           atol=1e-6, rtol=1e-6):
            raise ValueError("Ground-state density breaks crystal symmetry; disable DFPT symmetry")
        yield op


def band_map(g, op):
    """Full KS sewing matrix C(gk) B(k) = U(k) C(k), for a unitary operation."""
    return np.linalg.solve(g.c[op.targets], orbital_map(op, g.k) @ g.c)


def _seeds(little):
    """Select atom/direction columns spanning the displacement representation."""
    nat = len(little[0].perm)
    # An operation can mix axes, but never mixes two sites. Work with
    # three-dimensional spans at the individual sites to avoid a large SVD.
    spans = [np.empty((3, 0)) for _ in range(nat)]
    selected = []
    for atom in range(nat):
        for axis in range(3):
            if np.linalg.norm(np.eye(3)[:, axis]-spans[atom] @ spans[atom][axis]) < 1e-8:
                continue
            selected.append(3*atom+axis)
            for op in little:
                i = op.perm[atom]
                basis = spans[i]
                v = op.q[:, axis]
                v = v - basis @ (basis.T @ v)
                if np.linalg.norm(v) > 1e-8:
                    spans[i] = np.column_stack((basis, v/np.linalg.norm(v)))
    if any(s.shape[1] != 3 for s in spans):
        raise ValueError("Incomplete Cartesian displacement orbits")
    return np.array(selected)


@dataclass
class Star:
    source: int
    seeds: np.ndarray
    images: dict  # requested q index -> all operations from the representative

    @property
    def little(self):
        return self.images[self.source]


def stars(g, points, repeats, symmetry):
    """Cover just the requested points. Prefer small force cells and few solves."""
    if not symmetry:
        return [Star(i, np.arange(3*len(g.sites)), {i: ()}) for i in range(len(points))]
    ops = list(_operations(g))
    if not ops:
        raise ValueError("No mesh-compatible crystal operations")
    pending = set(range(len(points)))
    result = []
    while pending:
        q = points[min(pending)]
        members = sorted(i for i in pending if any(_same(image_q(op, q), points[i]) for op in ops))
        choices = []
        for i in members:
            seeds = _seeds([op for op in ops if _same(image_q(op, points[i]), points[i])])
            choices.append((np.prod(repeats[i]), len(seeds), i, seeds))
        _, _, source, seeds = min(choices)
        images = {i: [op for op in ops if _same(image_q(op, points[source]), points[i])]
                  for i in members}
        result.append(Star(source, seeds, images))
        pending.difference_update(members)
    return result


def _expansion(q, seeds, ops):
    # Each rotated seed is a linear combination of target Cartesian directions.
    # A right inverse both resolves the components and averages redundant images.
    maps = [displacement(op, q) for op in ops]
    basis = np.concatenate([d[:, seeds] for d in maps], axis=1)
    weights = np.linalg.pinv(basis, rcond=1e-9)
    n = len(basis)
    if not np.allclose(basis @ weights, np.eye(n), atol=1e-8):
        raise ValueError("Incomplete symmetry expansion of DFPT displacements")
    return zip(ops, maps, np.split(weights, len(ops)))


def restore_fields(mesh, q, seeds, ops, fields):
    """Rotate full quasi-periodic scalar fields from one star's seed perturbations."""
    from symbasis.grid import grid_action

    mesh = np.asarray(mesh)
    size = int(np.prod(mesh))
    fields = np.asarray(fields)
    if fields.shape != (len(seeds), size) or not np.isfinite(fields).all():
        raise ValueError("Expected one local perturbation per seed on the full FFT grid")
    xyz = np.indices(mesh).reshape(3, -1)
    result = np.zeros((3*len(ops[0].perm), size), complex)
    for op, _, weights in _expansion(q, seeds, ops):
        linear, shift = grid_action(mesh, op)
        raw = linear @ xyz + shift[:, None]
        target = np.ravel_multi_index(tuple(raw % mesh[:, None]), mesh)
        # g x = target + R. The field at target carries exp(-i q' R).
        phase = np.exp(-2j*np.pi*(image_q(op, q) @ (raw // mesh[:, None])))
        for field, row in zip(fields, weights):
            rotated = phase*field
            for j in np.flatnonzero(abs(row) > 1e-12):
                result[j, target] += row[j]*rotated
    return result


def restore(g, q, partner, seeds, ops, columns, vertices, diagnostics, *,
            pulay_vertices=None, dmu_seeds=None):
    """Expand force columns and electron-phonon vertices into one target q."""
    n = 3*len(g.sites)
    phi = np.zeros((n, n), complex)
    D = np.zeros((n, *vertices.shape[1:]), complex)
    D_pulay = np.zeros_like(D) if pulay_vertices is not None else None
    dmu = np.zeros((n, *np.shape(dmu_seeds)[1:]), complex) if dmu_seeds is not None else None
    errors = np.zeros((n, 3))
    for op, d, coeff in _expansion(q, seeds, ops):
        phi += d @ columns @ coeff
        if dmu is not None:
            # Chemical potential is crystal-invariant; only q=0 A_1g components survive.
            dmu += np.tensordot(coeff.T, dmu_seeds, axes=([1], [0]))
        # C(gk) T(k) = U(k) C(k). Keep both band maps, including arbitrary
        # phases and rotations in degenerate spaces at the two endpoints.
        t = band_map(g, op)
        left, right = t[partner], t.conj().swapaxes(-1, -2)
        for idx, (v, row, residual) in enumerate(zip(vertices, coeff, diagnostics[:, 1:])):
            rotated = left @ v @ right
            rotated_pulay = left @ pulay_vertices[idx] @ right if D_pulay is not None else None
            for j in np.flatnonzero(abs(row) > 1e-12):
                D[j, op.targets] += row[j]*rotated
                if D_pulay is not None:
                    D_pulay[j, op.targets] += row[j]*rotated_pulay
                errors[j] = np.maximum(errors[j], residual)
    if pulay_vertices is None and dmu_seeds is None:
        return phi, D, errors
    return phi, D, errors, D_pulay, dmu


def displaced_operations(wave, cell, atom, axis, dp):
    """Lift the stabilizer of the actual cosine displacement to its force cell."""
    from symbasis.force_orbits import closed_line, density_character
    from symbasis.group import Operation

    period = wave.g.period//cell.repeat if wave.g.alpha else None
    k = cell.super_k
    operations = []
    for action in cell_operations(wave, cell, atom, axis, period):
        if action.character != 1:
            continue
        op = action.primitive
        matches = _same((k @ np.linalg.inv(action.w))[:, None, :], k)
        if not np.all(matches.sum(axis=0) == 1) or not np.all(matches.sum(axis=1) == 1):
            continue
        lifted = Operation(action.w, (op.t+action.translation)/cell.repeat, op.q,
                           action.perm, action.shift, op.rotations*len(cell.cells),
                           False, False, False, matches.argmax(axis=1))
        # A geometric symmetry need not preserve an approximate tangent.
        if density_character(lifted, k, dp, tol=1.e-9) and density_character(lifted, k, cell.p[0]):
            operations.append(lifted)
    return tuple(operations) if closed_line(operations) else ()
