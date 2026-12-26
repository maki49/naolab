"""Unitary subgroups for Cartesian forces and finite-momentum operator derivatives."""
import numpy as np

from .group import directed_pairs, pair_orbits, project_forces


def density_character(op, k, density, *, signed=False, tol=1.e-11):
    """Return +1 or -1 on a real density line, or zero if the line moves.

    Test the actual AO matrices, including both ends of a directed transition.
    A degenerate eigenvalue alone gives no information about its chosen partner.
    """
    scale = np.max(abs(density))
    if not scale:
        return 1
    sign = None if signed else 1
    for p, target in zip(density, op.targets):
        image = op.transform(p[None], k[target], matrix=True)[0]
        other = density[target]
        if sign is None and np.max(abs(other)) > tol*scale:
            sign = 1 if np.vdot(image, other).real >= 0 else -1
        if sign is not None and np.max(abs(image-sign*other)) > tol*scale:
            return 0
    return sign


def closed_line(operations, signs=None):
    """Reject accidental partial groups at a numerical tolerance boundary.

    The linear part and the image of the first atom fix a Seitz operation
    modulo cell translations. Only used for real cell-periodic densities.
    """
    if signs is None:
        signs = [1]*len(operations)
    chars = {(tuple(op.w.flat), op.perm[0]): s for op, s in zip(operations, signs)}
    return all(chars.get((tuple((a.w @ b.w).flat), a.perm[b.perm[0]])) == x*y
               for a, x in zip(operations, signs) for b, y in zip(operations, signs))


def ri_operations(operations, screened):
    """Component cutoffs commute with Cartesian sign changes in real harmonics."""
    if not screened:
        return operations
    # Even an axis swap may mix the real d harmonics. Restrict screened
    # contractions to operations that leave every Cartesian axis on its line.
    return tuple(op for op in operations if np.all(abs(abs(op.q.diagonal())-1.) < 1.e-12))


def bond_weights(operations):
    """Representative directed (I,J) and multiplicity, independent of MPI ownership.

    All images of a given pair are kept. If k pairs are also reduced, supply
    only the subgroup fixing the momentum pair, never two independent orbits
    of the full group.
    """
    perms = np.array([op.perm for op in operations])
    if len(perms) < 2 or np.all(perms == perms[0]):
        return None
    n = perms.shape[1]
    seen = np.eye(n, dtype=bool)
    weights = {}
    for i, j in np.ndindex(n, n):
        if not seen[i, j]:
            a, b = perms[:, i], perms[:, j]
            seen[a, b] = True
            weights[i, j] = len(set(zip(a, b)))
    return weights


def displacement_line(operations, q, atom, axis):
    """Little-group stabilizer of a Cartesian seed and its complex character."""
    for op in operations:
        sign = op.q[axis, axis]
        if op.perm[atom] == atom and abs(abs(sign)-1.) < 1.e-10:
            yield op, np.sign(sign)*np.exp(-2j*np.pi*(op.shift[atom] @ q))


def derivative_pairs(line):
    """Orbit weights before projection of a directed (k+q,k) source."""
    return directed_pairs(pair_orbits([op for op, _ in line]))


def project_derivative(line, k, q, partial):
    """Restore dH(k+q,k) from weighted representatives in the displacement line."""
    out = np.zeros_like(partial)
    for op, character in line:
        # transform applies U(k) on the two legs. Supply the extra row phase
        # for U(k+q), and undo the transformation of the displacement itself.
        factor = np.exp(-2j*np.pi*(op.row_shift @ q))*character.conjugate()
        for matrix, target in zip(partial, op.targets):
            image = op.transform(matrix[None], k[target], matrix=True)[0]
            out[target] += factor[:, None]*image
    return out/len(line)


class BondOrbits:
    """Reduce only the differentiated bonds. The k sums remain complete."""

    def __init__(self, operations, screened):
        self.operations = ri_operations(operations, screened)
        self.weights = bond_weights(self.operations)

    def restore(self, force):
        return project_forces(self.operations, force) if self.weights is not None else force
