"""Frozen interactions between parallel-transported Bloch pair densities."""
import numpy as np

from periodic.mesh import bvk_mesh
from .integrals import fit_periodic
from .products import PairProducts


class MovingProducts:
    """Unit-weight RI vertices in Ha, summed over spinor components.

    Keep directed derivatives even for periodic images of the same atom.
    They are needed both at finite q and for one-sided auxiliary motion.
    With connection=None only the electronic coefficients rotate. Reuse
    equilibrium integrals when supplied and skip all geometry derivatives.
    """
    def __init__(self, g, connection, counts, comm, options, *, thresholds=None, grad_thresholds=None,
                 screening=None, hessians=False, integrals=None):
        self.connection = connection
        self.c = g.c if g.nspin == 4 else g.c[:, None]
        mesh = bvk_mesh(g.k, g.weights)
        if integrals is None:
            cs, vs, self.dc, self.dv, *self.second = fit_periodic(
                g.lattice, g.sites, g.species, g.orbital_files, mesh, options, comm,
                derivatives=connection is not None, hessians=hessians)
        else:
            if connection is not None or hessians:
                raise ValueError("Equilibrium RI integrals cannot supply geometry derivatives")
            cs, vs = integrals
        self.base = PairProducts.from_blocks(mesh, g.k, counts, None, cs, vs, np.inf,
                                             thresholds=thresholds, comm=comm)
        self.comm, self.counts = comm, counts
        self.aux_counts = [s.stop-s.start for s in self.base.aux]
        self.grad_thresholds = grad_thresholds
        self.screened = {}
        if screening is not None:
            vq, wq = screening
            for i, point in enumerate(self.base.indices):
                key = tuple(point % mesh)
                v = self.base.vq[key]
                if not np.allclose(v, vq[i], atol=1e-9, rtol=1e-9):
                    raise ValueError("Screening and kernel RI metrics disagree")
                w = wq[i]
                # Freeze W in real space. Extend W-v by Coulomb projection
                # on the *equilibrium* auxiliary functions on each side.
                self.screened[key] = w, None if connection is None else np.linalg.solve(v, w).conj().T

    def vertex(self, k, l, bands, other):
        base, c = self.base, self.c
        left, right = c[k, :, :, bands], c[l, :, :, other]
        b = sum(base.vertex(k, l, slice(None), rotations=(x, y)) for x, y in zip(left, right))
        return b.reshape(base.naux, left.shape[-1], right.shape[-1])

    def derivative_products(self, axis, *, second=False):
        dc, dv = self.second if second else (self.dc, self.dv)
        # First-derivative screening thresholds are in different units.
        thresholds = None if second else self.grad_thresholds
        result = PairProducts(self.base.mesh, self.base.k, self.counts, self.aux_counts,
                              None, dc[axis], dv[axis], thresholds, self.comm)
        if second:
            # Two derivatives of V_AB(R) are even under (A,B,R) -> (B,A,-R).
            # Average the independently interpolated directions after the MPI sum.
            for v in result.vq.blocks.values():
                v[:] = .5*(v+v.conj().T)
        return result

    def directions(self):
        """Keep only one axis of the Fourier-transformed gradient at a time."""
        for axis in range(3):
            grad = self.derivative_products(axis)
            yield PairDerivative(self, grad, self.connection[:, axis])


class PairDerivative:
    def __init__(self, products, grad, connection):
        self.products, self.grad, self.connection = products, grad, connection
        self.screened_dv = {}

    def _add_ket(self, out, k, p, left, right, *, conjugate=False):
        """Derivative on the second orbital, from l to p=l+q.

        C_ij(R) is fitted at auxiliary centre i. Moving the translated
        orbital j gives +dC with phase p. Moving the anchored orbital i
        gives -dC with the unchanged translated bra phase -k.
        """
        base = self.products.base
        for bra, ket in zip(left, right):
            for u, aux, h, dh in zip(base.ao, base.aux, base.half, self.grad.half):
                local = bra[u].conj().T
                b = local @ h[p]
                b[:, :, u] += (h[k].conj() @ bra.conj()).swapaxes(-1, -2)
                db = local @ dh[p]
                db[:, :, u] -= (dh[k].conj() @ bra.conj()).swapaxes(-1, -2)
                db = db - b @ self.connection[p]
                for atom, cols in enumerate(base.ao):
                    part = db[:, :, cols] @ ket[cols]
                    out[atom, aux] += part.conj().swapaxes(-1, -2) if conjugate else part

    def vertex(self, k, l, bands, other):
        return self.products.vertex(k, l, bands, other)

    def _tangent(self, k, l, bands, other, plus, minus):
        base, c = self.products.base, self.products.c
        left, right = c[k, :, :, bands], c[l, :, :, other]
        db = np.zeros((len(base.ao), base.naux, left.shape[-1], right.shape[-1]), complex)
        self._add_ket(db, k, plus[l], left, right)
        self._add_ket(db, l, minus[k], right, left, conjugate=True)
        return db

    def _metric(self, t, screened):
        dv = self.grad.vq[t]
        if screened:
            metric, projection = self.products.screened[t]
            if t not in self.screened_dv:
                self.screened_dv[t] = projection @ dv
            return metric, self.screened_dv[t]
        return self.products.base.vq[t], dv

    def pair(self, k, l, bands, other, plus, minus, *, screened=False):
        """Return B(k,l) and the metric-weighted tangent at t'=l-k+q.

        Both orbital legs, both RI fit centres and the motion of the
        auxiliary ket are included. The opposite density supplies the
        auxiliary bra variation.
        """
        base = self.products.base
        b = self.vertex(k, l, bands, other)
        db = self._tangent(k, l, bands, other, plus, minus)
        metric, dv = self._metric(base.transfer(k, plus[l]), screened)
        for i, aux in enumerate(base.aux):
            a = db[i].reshape(base.naux, -1)
            a[:] = metric @ a + dv[:, aux] @ b[aux].reshape(aux.stop-aux.start, -1)
        return b, db

    def direct_pairs(self, k, l, K, L, occ, virt, plus, minus, *, screened):
        """Factors of d(H^H V E), with both metric actions on the occupied pair.

        H has transfer t=l-k and E has t-q=L-K. Moving the auxiliary
        ket on E gives H^H dV(t)[:,A] E[A]. Accumulate its adjoint on
        dH[A] to avoid a dense metric multiply per virtual pair and atom.
        """
        base = self.products.base
        h, dh = self.pair(k, l, occ, occ, minus, plus, screened=screened)
        metric, dv = self._metric(base.transfer(k, l), screened)
        flat = h.reshape(base.naux, -1)
        extra = (dv.conj().T @ flat).reshape(h.shape)
        for atom, aux in enumerate(base.aux):
            dh[atom, aux] += extra[aux]
        h = (metric.conj().T @ flat).reshape(h.shape)
        e = self.vertex(K, L, virt, virt)
        de = self._tangent(K, L, virt, virt, plus, minus)
        return h, dh, e, de
