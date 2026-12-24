"""Unitary little-group reduction of static screening at fixed q."""
import numpy as np
from scipy.sparse.linalg import LinearOperator

from linalg import solve_linear
from symbasis.basis import intertwiners
from symbasis.group import little_group
from symbasis.pairs import TransitionMap
from symbasis.sewing import PairSymmetry, band_sewing
from .symmetry import displacement


class ResponseSpace:
    """Orthonormal weighted KS pairs with rows (k, initial, final).

    The correction dP - rhs has only ov and vo components. The known
    occupied-occupied metric contribution stays in the original AO rhs.
    """
    def __init__(self, wave):
        g = wave.g
        self.partner = wave.partner
        self.c, self.dual = g.c, g.ints.s @ g.c
        self.sqrtw = np.sqrt(g.weights)[:, None, None]
        ref, ops = little_group(wave.little_group, wave.q)
        self.operations = ops
        self.irreps = ref.matrices
        self.displacements = np.array([displacement(op, wave.q) for op in ops])
        o, v = slice(0, g.no), slice(g.no, g.c.shape[-1])
        occ, virt = band_sewing(ops, wave.partner, g.k, g.c, g.ints.s, g.e, o, v)
        self.branches = [(o, v, PairSymmetry(ref, ops, wave.q, wave.partner, occ, virt)),
                         (v, o, PairSymmetry(ref, ops, wave.q, wave.partner, virt, occ))]

    def pack(self, dp):
        """Unweighted AO dP -> sqrt(w_k) (C_K^H S_K dP S_k C_k)^T."""
        return self.sqrtw*(self.dual[self.partner].conj().swapaxes(1, 2) @ dp
                           @ self.dual).swapaxes(1, 2)

    def unpack(self, pairs):
        return (self.c[self.partner] @ pairs.swapaxes(1, 2)
                @ self.c.conj().swapaxes(1, 2))/self.sqrtw

    def blocks(self, directions):
        for label, irrep in enumerate(self.irreps):
            # A Cartesian source can excite multiple irreps. In one irrep
            # all partners share a reduced operator. Find independent source
            # combinations on the requested rows of the displacement basis.
            basis = intertwiners((self.displacements,), irrep)
            if not basis.shape[1]:
                continue
            d = irrep.shape[-1]
            rows = (np.asarray(directions)[:, None]*d+np.arange(d)).ravel()
            u, values, _ = np.linalg.svd(basis[rows].toarray(), full_matrices=False)
            mix = u[:, values > 1.e-10]
            if mix.shape[1] and any(sym.multiplicities[label] for _, _, sym in self.branches):
                yield ResponseBlock(self, label, mix)


class ResponseBlock:
    """Both orientations of one irrep, coupled by the induced potential."""
    def __init__(self, space, label, mix):
        self.space, self.label, self.mix = space, label, mix
        self.irrep = space.irreps[label]
        self.dimension = self.irrep.shape[-1]
        self.size = 0
        self.parts = []
        for initial, final, sym in space.branches:
            if sym.multiplicities[label]:
                mapping = TransitionMap(sym, label, collect=lambda f: f())
                sl = slice(self.size, self.size+mapping.size)
                self.parts.append((initial, final, sl, mapping))
                self.size = sl.stop

    def project(self, pairs, partner=0):
        out = np.empty(self.size, complex)
        for initial, final, sl, mapping in self.parts:
            out[sl] = mapping.project(pairs[:, initial, final], partner)
        return out

    def expand(self, z, partner=0):
        pairs = np.zeros_like(self.space.c, dtype=complex)
        for initial, final, sl, mapping in self.parts:
            pairs[:, initial, final] = mapping.expand(z[sl], partner).reshape(mapping.sym.shape)
        return pairs

    def apply(self, wave, z):
        """J^H (1 - chi_0 K) J on one partner, retaining the native AO action."""
        dp = self.space.unpack(self.expand(z))
        return z - self.project(self.space.pack(wave.induced_response(dp)))

    def solve(self, wave, sources, out, tol):
        # For displacement embeddings L the projected right sides are
        # B[:,s,a] = sum_t b_t L[s,a,t]^*. Thus B = (B U) U^H for the
        # orthonormal basis U of the selected rows' column space.
        rhs = np.column_stack([self.project(p, a) for p in sources
                               for a in range(self.dimension)])
        last = value = None

        def action(z):
            # GMRES and the final true-residual check can request the same iterate.
            nonlocal last, value
            if last is None or not np.array_equal(z, last):
                last, value = z.copy(), self.apply(wave, z)
            return value.copy()

        op = LinearOperator((self.size, self.size), matvec=action, dtype=complex)
        iterations = []
        sol = np.empty((self.size, self.mix.shape[1]), complex)
        for j, b in enumerate((rhs @ self.mix).T):
            sol[:, j] = solve_linear(op, b, method="gmres", tol=tol, atol=tol*1.e-3,
                                     callback=iterations.append)
        cols = (sol @ self.mix.conj().T).reshape(self.size, len(out), self.dimension)
        for i, x in enumerate(out):
            for a in range(self.dimension):
                x += self.expand(cols[:, i, a], a)
        return len(iterations)


def screen(wave, directions, rhs, tol):
    """Solve corrections in independent irrep coordinates, sharing each block."""
    space = wave.response_space
    sources = [space.pack(wave.induced_response(b[0])) for b in rhs]
    out = np.zeros_like(sources)
    counts = np.zeros(len(directions), int)
    labels, sizes, nrhs, steps = [], [], [], []
    for block in space.blocks(directions):
        n = block.solve(wave, sources, out, tol)
        labels.append(block.label)
        sizes.append(block.size)
        nrhs.append(block.mix.shape[1])
        steps.append(n)
        active = np.linalg.norm(block.mix.reshape(len(directions), -1), axis=1) > 1.e-10
        counts[active] += n
    wave.symmetry_info = dict(symmetry_basis=True, response_irreps=np.asarray(labels, int),
                              response_block_sizes=np.asarray(sizes, int),
                              response_block_rhs=np.asarray(nrhs, int),
                              response_block_iterations=np.asarray(steps, int),
                              response_refinements=np.zeros(len(directions), int))
    return [b+space.unpack(x)[None] for b, x in zip(rhs, out)], counts
