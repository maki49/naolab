"""Longitudinal spin derivatives of a real ground state. Potentials are in Ry."""
from itertools import combinations_with_replacement, product

import numpy as np

from .libxc import collinear_xc, lr_sigma_floor
from .hybrids import Hybrid


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def sigma_variation(ground, change):
    a, b = ground
    x, y = change
    return np.stack((2*dot(a, x), dot(a, y)+dot(b, x), 2*dot(b, y)))


def flux(vsigma, gradients):
    uu, ud, dd = np.moveaxis(vsigma, -1, 0)
    a, b = gradients
    return (2*uu[..., None]*a + ud[..., None]*b, ud[..., None]*a + 2*dd[..., None]*b)


def symmetric_product(packed, vector):
    out = np.zeros_like(vector)
    for p, (i, j) in enumerate(combinations_with_replacement(range(len(vector)), 2)):
        out[i] += packed[..., p]*vector[j]
        if i != j:
            out[j] += packed[..., p]*vector[i]
    return out


def third_product(kxc, u):
    """Contract K_ijk u_j u_k directly from Libxc's packed rrr, rrs, rss, sss arrays."""
    result = np.zeros_like(u)
    for ns, field in enumerate(kxc):
        rho = combinations_with_replacement(range(2), 3-ns)
        sigma = combinations_with_replacement(range(2, 5), ns)
        for col, (r, s) in enumerate(product(rho, sigma)):
            indices = r+s
            for i in set(indices):
                others = list(indices)
                others.remove(i)
                j, k = others
                term = field[..., col]*u[j]*u[k]
                result[i] += term if j == k else 2*term
    return result


class SpinKernel:
    """Packed two-spin XC kernel. Gradients and divergence can be Bloch or real Gamma."""

    def __init__(self, grad, vs, fxc, kxc=(), jacobian=None):
        self.grad, self.vs, self.fxc = grad, vs, fxc
        self.kxc, self.jacobian = kxc, jacobian

    @classmethod
    def build(cls, rho, grad, model, library, *, third=False, ground=False):
        """Tabulate derivatives in (up, down) and (uu, ud, dd) order on the local grid."""
        sigma = jacobian = None
        name = getattr(model, "name", model)
        if name == "hf":
            return None
        if grad is not None:
            sigma = np.moveaxis(sigma_variation(grad, grad), 0, -1)*.5
        screened = isinstance(model, Hybrid) and name != "pbe0"
        floor = 0. if ground else lr_sigma_floor(name)/4
        if floor:
            # Equal spin components each carry one quarter of scalar sigma.
            # LC-wPBE needs protection only on the same-spin exchange terms.
            bound = floor if name == "hse" else np.array([floor, -np.inf, floor])
            jacobian = sigma > bound
            sigma = np.maximum(sigma, bound)
        alpha = model.full if name == "pbe0" else 0.
        _, vr, *fields = collinear_xc(np.moveaxis(rho, 0, -1), sigma, model if screened else name,
                                     library, order=3 if third else 2, alpha=alpha)
        vs = fields.pop(0) if grad is not None else None
        n = 3 if grad is not None else 1
        if not ground and not all(np.isfinite(a).all() for a in fields):
            raise FloatingPointError(f"Nonfinite spin derivatives of {name}")
        if ground and screened:
            valid = rho.min(axis=0) > 1.e-10
            vr = np.where(valid[..., None], vr, 0.)
            active = (rho.min(axis=0) > 1.e-6) & (np.minimum(sigma[..., 0], sigma[..., 2]) > 1.e-20)
            vs = np.where(active[..., None], vs, 0.)
        result = cls(grad, vs, fields[:n], fields[n:], jacobian)
        result.vrho = np.moveaxis(vr, -1, 0)
        return result

    def stabilize(self, lr):
        """Use LR curvature near singular screened-exchange stationary points."""
        if lr.jacobian is None:
            return
        finite = np.minimum(*(dot(a, a) for a in self.grad)) > 1.e-20
        for field in (self.vs, *self.fxc):
            finite &= np.isfinite(field).all(axis=-1)
        self.fxc = [np.where(finite[..., None], a, b) for a, b in zip(self.fxc, lr.fxc)]
        self.vs = np.where(finite[..., None], self.vs, lr.vs)

    def apply(self, dn, gradient, divergence):
        dv = symmetric_product(self.fxc[0], dn)
        if self.grad is not None:
            _, rs, ss = self.fxc
            dgrad = [gradient(r) for r in dn]
            ds = sigma_variation(self.grad, dgrad)
            rs = rs.reshape(*rs.shape[:-1], 2, 3)
            dv = dv + np.einsum("...ij,j...->i...", rs, ds)
            dvs = symmetric_product(ss, ds) + np.einsum("...ij,i...->j...", rs, dn)
            # Bloch gradients can be complex even for real input probes.
            dv = dv.astype(np.result_type(dv, ds), copy=False)
            for i, (a, b) in enumerate(zip(flux(np.moveaxis(dvs, 0, -1), self.grad), flux(self.vs, dgrad))):
                dv[i] -= divergence(a+b)
        return 2*dv

    def third(self, dn, gradient, divergence):
        """Derivative with respect to the ground density of dn^T fxc dn, for real dn."""
        if not self.kxc or np.iscomplexobj(dn):
            raise ValueError("Real spin densities and third-order XC coefficients are required")
        if self.grad is None:
            return 2*third_product(self.kxc, dn)
        dg = [gradient(r) for r in dn]
        ds = sigma_variation(self.grad, dg)
        q = sigma_variation(dg, dg)
        _, rs, ss = self.fxc
        rs = rs.reshape(*rs.shape[:-1], 2, 3)
        first = symmetric_product(ss, ds) + np.einsum("...ij,i...->j...", rs, dn)
        second = third_product(self.kxc, np.concatenate((dn, ds)))
        second[:2] += np.einsum("...ij,j...->i...", rs, q)
        second[2:] += symmetric_product(ss, q)
        # Only derivatives through the argument of Libxc carry the floor Jacobian.
        ds2 = np.moveaxis(second[2:], 0, -1)
        if self.jacobian is not None:
            ds2 *= self.jacobian
        for i, (a, b) in enumerate(zip(flux(ds2, self.grad), flux(np.moveaxis(first, 0, -1), dg))):
            second[i] -= divergence(a+2*b)
        return 2*second[:2]
