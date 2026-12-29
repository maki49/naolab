"""Mixed derivatives of RI band pairs with two independent Bloch transfers."""
from functools import lru_cache

import numpy as np


def splits(legs):
    """Leibniz rule for labelled legs. Repeated directions occur twice."""
    for mask in range(1 << len(legs)):
        yield (tuple(l for i, l in enumerate(legs) if mask & (1 << i)),
               tuple(l for i, l in enumerate(legs) if not mask & (1 << i)))


class PairCurvature:
    """One Cartesian axis pair. A leg is (momentum index, 3*atom+axis).

    For two directions store the equilibrium and at most three derivative
    half transforms. Differentiate before taking the adjoint of a density,
    reversing the momentum of each differentiation on that side.
    """

    def __init__(self, products, frame, partner, minus, axes=None, derivatives=None, correction=None,
                 rotations=None):
        self.products, self.frame = products, frame
        self.base = base = products.base
        self.kplus, self.minus = partner, minus
        self.shifts = base.indices[partner[:, 0]] - base.indices[0]
        self.tables = {(): base}
        if frame is not None:
            self.tables.update({(axes[0],): derivatives[0], (axes[1],): derivatives[1], axes: derivatives[-1]})
        self.correction = correction
        self.rotations = rotations

    def _table(self, legs):
        return self.tables[tuple(sorted(i % 3 for _, i in legs))]

    def reverse(self, legs):
        return tuple((self.minus[q], i) for q, i in legs)

    def _shift(self, k, legs):
        for q, _ in legs:
            k = self.kplus[q, k]
        return k

    def _coeff(self, k, bands, legs):
        c = self.products.c[k, :, :, bands]
        if not legs:
            return c
        out = self._shift(k, legs)
        if self.frame is None:
            moved = np.zeros_like(c, dtype=complex)
        else:
            moved = self.frame.coefficients(c, out, [i for _, i in legs],
                                            [self.kplus[q, k] for q, _ in legs])
        if self.rotations is None:
            return moved
        # C_PT exp(sum u_I T^I). The independent second generator enters
        # through the linear kernel action, before projecting the electronic Hessian.
        coeff = self.products.c
        for a, (q, i) in enumerate(legs):
            t = self.rotations[q][i, k, :, bands]
            if len(legs) == 1:
                moved += coeff[out] @ t
            else:
                mid = self.kplus[q, k]
                p, j = legs[1-a]
                if self.frame is not None:
                    moved += self.frame.coefficients(coeff[mid] @ t, out, [j], [out])
                moved += .5*coeff[out] @ (self.rotations[p][j, mid] @ t)
        return moved

    def _translated(self, k, bands, legs):
        """Derivative of sum_jR e^(ikR) C_aj(R) c_j(k) for each anchor a.

        Every derivative of the fit can move the anchor (-) or a translated
        orbital (+). Only the latter changes the Fourier phase of that half.
        """
        base = self.base
        c = self.products.c
        nb = c[k, 0, :, bands].shape[-1]
        out = [np.zeros((c.shape[1], aux.stop-aux.start, u.stop-u.start, nb), complex)
               for u, aux in zip(base.ao, base.aux)]
        for fit, coeff in splits(legs):
            if fit and self.frame is None:
                continue
            rotation = self._coeff(k, bands, coeff)
            half = self._table(fit).half
            for anchor, translated in splits(fit):
                a = {i//3 for _, i in anchor}
                b = {i//3 for _, i in translated}
                if len(a) > 1 or len(b) > 1:
                    continue
                cols = base.ao[next(iter(b))] if b else slice(None)
                right = rotation[:, cols]
                l = self._shift(k, coeff + translated)
                for atom in a or range(len(out)):
                    h = half[atom][l, :, :, cols]
                    value = h.reshape(-1, right.shape[1]) @ right
                    out[atom] += (-1)**len(anchor)*value.reshape(out[atom].shape)
        return out

    def vertex_function(self, left, right):
        """Return a bounded cache for one band window. Release it between axis pairs."""
        nc = self.products.c.shape[-1]
        width = max(len(range(nc)[left]), len(range(nc)[right]))
        size = 16*self.products.c.shape[1]*width*np.dot(self.products.counts, self.products.aux_counts)
        windows = (left, right)
        # Cache Y rather than all (k,l) band pairs. Large panels stream.
        @lru_cache(maxsize=int((64 << 20)//max(1, size)))
        def translated(k, channel, legs):
            return self._translated(k, windows[channel], legs)

        def vertex(k, l, legs):
            # L_k^H Y_l + Y_k^H L_l. L is the on-centre coefficient.
            out = np.zeros((self.base.naux, len(range(nc)[left]), len(range(nc)[right])), complex)
            for a, b in splits(legs):
                reverse = self.reverse(a)
                x = self._coeff(k, left, reverse)
                y = self._coeff(l, right, b)
                tx = translated(k, 0, reverse)
                ty = translated(l, 1, b)
                for u, aux, hx, hy in zip(self.base.ao, self.base.aux, tx, ty):
                    for bra, ket, h, g in zip(x, y, hx, hy):
                        out[aux] += bra[u].conj().T @ g + h.conj().swapaxes(1, 2) @ ket[u]
            return out
        return vertex

    def _transfer(self, t, legs):
        for q, _ in legs:
            t = (t+self.shifts[q]) % self.base.mesh
        return tuple(t)

    def _metric(self, t, legs, value, *, side=None):
        """Apply V_uu, V_u0 (bra only) or V_0u (ket only) to an auxiliary vector."""
        table = self._table(legs).vq
        out = np.zeros_like(value)
        for bra, ket in splits(legs):
            if (bra and side == "ket") or (ket and side == "bra"):
                continue
            rows = {i//3 for _, i in bra}
            cols = {i//3 for _, i in ket}
            if len(rows) > 1 or len(cols) > 1:
                continue
            u = self.base.aux[next(iter(rows))] if rows else slice(None)
            v = self.base.aux[next(iter(cols))] if cols else slice(None)
            metric = table[self._transfer(t, ket)]
            out[u] += (-1)**len(bra)*(metric[u, v] @ value[v])
        return out

    def weighted(self, vertex, t, legs, *, screened):
        """Derivative of W_uu b, where W_uu = V_uu + V_u0 H_scr V_0u."""
        if self.frame is None:
            # The whole transfer is on the rotated band pair. The auxiliary
            # basis is fixed, so W acts directly without metric derivatives.
            key = self._transfer(t, legs)
            metric = self.products.screened[key][0] if screened else self.base.vq[key]
            b = vertex(legs)
            return (metric @ b.reshape(self.base.naux, -1)).reshape(b.shape)
        out = 0.
        for metric, pair in splits(legs):
            b = vertex(pair)
            flat = b.reshape(self.base.naux, -1)
            initial = self._transfer(t, pair)
            out += self._metric(initial, metric, flat)
            if screened:
                for bra, ket in splits(metric):
                    v = self._metric(initial, ket, flat, side="ket")
                    w = self._transfer(initial, ket)
                    out += self._metric(w, bra, self.correction[w] @ v, side="bra")
        return out.reshape(b.shape)


def curvatures(products, frame, partner, minus, *, rotations=None, first=False):
    """Build H_scr at equilibrium once. Keep at most one RI Hessian component."""
    if frame is None:
        # One equilibrium half transform and one cache for all directions.
        yield (None, None), PairCurvature(products, None, partner, minus, rotations=rotations)
        return
    correction = {}
    for t, (w, _) in products.screened.items():
        v = products.base.vq[t]
        correction[t] = np.linalg.solve(v.T, np.linalg.solve(v, w-v).T).T
    for x in range(3):
        dx = products.derivative_products(x)
        if first:
            yield (x, None), PairCurvature(products, frame, partner, minus, (x, x), (dx, dx, None),
                                          correction, rotations)
            continue
        for y in range(x, 3):
            dy = dx if y == x else products.derivative_products(y)
            dxy = products.derivative_products(frame.component[x][y], second=True)
            yield (x, y), PairCurvature(products, frame, partner, minus, (x, y), (dx, dy, dxy), correction, rotations)
            del dy, dxy
