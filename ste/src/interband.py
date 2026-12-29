"""Block diagonalization in the KS valence and conduction spaces.

An operator with transfer q has rows at k+q and columns at k. Products
always route the right factor first, including for two complex phonon modes.
"""
import numpy as np

from periodic.mesh import k_partners


def _spin(op, spin, collinear):
    return op[spin] if collinear else op


class Interband:
    """Keep first-order blocks, never the electronic two-mode Hessian."""

    def __init__(self, basis, *, keep_diagonal=False):
        self.basis, self.keep_diagonal = basis, keep_diagonal
        self.collinear = basis.g.nspin == 2
        self.partner = np.stack([r.partner for r in basis.roots])
        self.plus = np.array([k_partners(basis.q, np.ones(len(basis.q)), q) for q in basis.q])
        self.cuts = {}
        for spin, occ, virt, _ in basis.roots[0].channels:
            # The LR window can be narrower than the intermediate KS space.
            if occ.stop != virt.start:
                raise ValueError("Expected adjacent valence and conduction windows")
            self.cuts[spin] = occ.stop
        self.first = {}
        self.action = None

    def _blocks(self, op):
        for spin, no in self.cuts.items():
            a = _spin(op, spin, self.collinear)
            yield spin, a[..., :no, no:], a[..., no:, :no]

    def _rotate(self, q, op):
        """T_ij = D_ij/(eps_j-eps_i) across the gap. No intraband denominators."""
        t = np.zeros_like(op, dtype=complex)
        for spin, vc, cv in self._blocks(t):
            no = self.cuts[spin]
            e = _spin(self.basis.g.e, spin, self.collinear)
            a = _spin(op, spin, self.collinear)
            left = e[self.partner[q]]
            dv = e[:, None, no:]-left[:, :no, None]
            dc = e[:, None, :no]-left[:, no:, None]
            if np.any(dv <= 0) or np.any(dc >= 0):
                raise ValueError("Interband transport requires a positive occupied-empty gap")
            vc[:] = a[..., :no, no:]/dv
            cv[:] = a[..., no:, :no]/dc
        return t

    def add(self, q, vertices, valid):
        # For the one-body Hessian retain just the two cross-gap rectangles.
        # L2 also needs D_diag to rotate the kernel legs to second order.
        for nu in np.flatnonzero(valid):
            d = vertices[nu]
            if self.keep_diagonal:
                self.first[q, nu] = d.copy()
            else:
                self.first[q, nu] = [(vc.copy(), cv.copy()) for _, vc, cv in self._blocks(d)]

    def _vertex(self, key):
        d = self.first[key]
        if self.keep_diagonal:
            return d
        a = np.zeros((*self.basis.g.e.shape, self.basis.g.e.shape[-1]), complex)
        for (_, vc, cv), (v, c) in zip(self._blocks(a), d):
            vc[:], cv[:] = v, c
        return a

    def add_linear(self, coupling, action):
        """Apply the first generator and retain the map for the streamed second derivative."""
        self.action = action
        for key in self.first:
            i, nu = key
            coupling[i, nu] += action(i, self._rotate(i, self._vertex(key)))

    def cartesian(self, z):
        """Cartesian rotation generators in the span of the retained phonons.

        Invert the same mode transform for both occupied and empty legs.
        No conjugacy assumption on the eigenvectors at opposite momenta.
        """
        out = []
        for q, block in enumerate(z):
            v = np.zeros((len(block), *self.basis.g.e.shape, self.basis.g.e.shape[-1]), complex)
            for nu in range(len(block)):
                if (q, nu) in self.first:
                    v[nu] = self._rotate(q, self.first[q, nu])
            out.append(np.tensordot(np.linalg.pinv(block.T), v, axes=1))
        return out

    def project(self, q, op):
        """Linear part in D or D2, including the L2 kernel's generator response."""
        result = np.stack([value for _, _, value in self.basis.scattering(self.basis.q[q], op)])
        if self.action is not None:
            result = result+self.action(q, self._rotate(q, op))
        return result

    def _commutator(self, a, b, d, t):
        """[D_a,T_b]. Dense products only for the two cross-gap rectangles of T."""
        ka, kb = self.partner[a], self.partner[b]
        result = np.zeros_like(t)
        for spin, vc, cv in self._blocks(t):
            n = self.cuts[spin]
            x = _spin(d, spin, self.collinear)
            y = _spin(result, spin, self.collinear)
            if self.keep_diagonal:
                y[:, :, :n] = x[kb, :, n:] @ cv
                y[:, :, n:] = x[kb, :, :n] @ vc
                y[:, :n] -= vc[ka] @ x[:, n:]
                y[:, n:] -= cv[ka] @ x[:, :n]
            else:
                y[:, :n, :n] = x[kb, :n, n:] @ cv - vc[ka] @ x[:, n:, :n]
                y[:, n:, n:] = x[kb, n:, :n] @ vc - cv[ka] @ x[:, :n, n:]
        return result

    def accumulate(self, quadratic):
        """Add only terms bilinear in first derivatives, in the original mode gauge."""
        keys = sorted(self.first)
        for n, a in enumerate(keys):
            q, nu = a
            d = self._vertex(a)
            t = self._rotate(q, d)
            for b in keys[n:]:
                p, mu = b
                if a == b:
                    value = .5*self._commutator(q, q, d, t)
                else:
                    f = self._vertex(b)
                    value = .25*(self._commutator(q, p, d, self._rotate(p, f))
                                 + self._commutator(p, q, f, t))
                # The off-block generator gets [D_diag,T] at full weight.
                # The diagonal effective Hamiltonian gets [D_off,T]/2.
                if self.keep_diagonal:
                    for _, vc, cv in self._blocks(value):
                        vc *= 2
                        cv *= 2
                block = self.project(self.plus[q, p], value)
                quadratic[q, p, nu, mu] += block
                if a != b:
                    quadratic[p, q, mu, nu] += block
