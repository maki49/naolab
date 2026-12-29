"""Grid XC energy, spin potentials and longitudinal linear response in Ry."""
import numpy as np

from .hybrids import Hybrid, RSH
from .libxc import collinear_xc, derivatives_lda, ground_state_xc, pbe_coefficients
from .response import gga_potential, gga_response


def _gradient(fft, field):
    ig = 1j*fft.g*fft.keep[..., None]
    return fft.field(ig*fft.spectrum(field)[..., None])


def _divergence(fft, flux):
    ig = 1j*fft.g*fft.keep[..., None]
    return fft.field(_dot(ig, fft.spectrum(flux)))


def _dot(left, right):
    return np.einsum("...i,...i->...", left, right)


def _flux(vsigma, gradients):
    uu, ud, dd = np.moveaxis(vsigma, -1, 0)
    a, b = gradients
    return (2*uu[..., None]*a + ud[..., None]*b, ud[..., None]*a + 2*dd[..., None]*b)


def _symmetric_product(packed, vector):
    """Contract Libxc's upper triangle without expanding a matrix on every grid point."""
    n = len(vector)
    result = np.zeros_like(vector)
    for p, (i, j) in enumerate(zip(*np.triu_indices(n))):
        result[i] += packed[..., p]*vector[j]
        if i != j:
            result[j] += packed[..., p]*vector[i]
    return result


class SpinorXC:
    """Local spin frame for n,mx,my,mz. Return V I + B.sigma in Ry."""
    def __init__(self, fields, core, fft, functional, library=None, *, axis=None, alpha=0., omega=.11):
        n, m = fields[0]+core, fields[1:]
        length = np.linalg.norm(m, axis=0)
        if axis is not None:
            # A collinear texture may reverse sign. Preserve the same spin
            # labels across such a node when taking the GGA gradients.
            length = np.where(np.einsum("i,i...->...", axis, m) < 0, -length, length)
        direction = np.divide(m, length, out=np.zeros_like(m), where=abs(length) > 1e-14)
        n = abs(n)
        length = np.clip(length, -n, n)
        split = .5*np.stack((n+length, n-length))
        xc = LocalXC(split, fft, functional, library, alpha=alpha, omega=omega)
        self.eps = xc.eps
        self.v = np.empty_like(fields)
        self.v[0] = .5*(xc.v[0]+xc.v[1])
        self.v[1:] = .5*(xc.v[0]-xc.v[1])*direction


class LocalXC:
    """Input and potential have shape (nspin, nx_local, ny, nz). Include frozen cores in rho."""
    def __init__(self, rho, fft, functional, library=None, *, response=False, alpha=0., omega=.11):
        self.nspin = len(rho)
        if isinstance(functional, Hybrid) and functional.name not in RSH:
            functional = functional.name
        screened = isinstance(functional, Hybrid) or functional == "hse"
        self.gga = screened or functional in ("pbe", "pbesol", "pbe0")
        self.kernel = None
        if response and functional not in ("lda", "pbe", "pbesol", "pbe0"):
            raise ValueError("LocalXC response requires LDA, PBE, PBEsol or the local part of PBE0")
        if functional == "hf":
            self.eps = np.zeros_like(rho[0])
            self.v = np.zeros_like(rho)
            return
        if self.gga:
            self.grad = np.array([_gradient(fft, r).real for r in rho])
        if self.nspin == 1:
            r = rho[0]
            sigma = _dot(self.grad[0], self.grad[0]) if self.gga else None
            eps, vr, vs = ground_state_xc(abs(r), sigma, functional, library, alpha=alpha, omega=omega)
            if screened:
                vs = np.where((abs(r) > 1.e-6) & (sigma > 1.e-20), vs, 0.)
            if self.gga:
                vr = gga_potential(r, self.grad[0], sigma, (vr, vs),
                                   lambda flux: _divergence(fft, flux).real)
            self.v = 2*vr[None]
            if response:
                if self.gga:
                    active = (r > 1e-6) & (sigma >= 1e-10)
                    _, _, rr, rs, ss = pbe_coefficients(abs(r), np.where(active, sigma, 0.), library, 2,
                                                        1e-10, alpha=alpha, functional=functional)
                    self.kernel = (vs, rr, rs*active, ss*active)
                else:
                    self.kernel = derivatives_lda(abs(r), library, order=2, density_cutoff=1e-10)[1]
        elif self.nspin == 2:
            sigma = None
            if self.gga:
                a, b = self.grad
                sigma = np.stack((_dot(a, a), _dot(a, b), _dot(b, b)), -1)
            eps, vr, *rest = collinear_xc(np.moveaxis(rho, 0, -1), sigma, functional, library,
                                          order=2 if response else 1, alpha=alpha, omega=omega)
            if screened:
                # Match ABACUS cal_sgn_vxc. At stationary points Libxc's
                # screened-exchange v_sigma can amplify FFT rounding noise
                # into a spurious symmetry-breaking magnetic field.
                valid = rho.min(axis=0) > 1.e-10
                eps = np.where(valid, eps, 0.)
                vr = np.where(valid[..., None], vr, 0.)
                active = (rho.min(axis=0) > 1.e-6) & (np.minimum(sigma[..., 0], sigma[..., 2]) > 1.e-20)
                rest[0] = np.where(active[..., None], rest[0], 0.)
            self.v = 2*np.moveaxis(vr, -1, 0)
            if self.gga:
                self.vs = rest.pop(0)
                for v, flux in zip(self.v, _flux(self.vs, self.grad)):
                    v -= 2*_divergence(fft, flux).real
            if response:
                self.kernel = rest
        else:
            raise ValueError("Use one or two spin channels")
        self.eps = 2*eps

    def apply(self, dn, fft):
        """Apply fxc at q to a spin density, including any prescribed core displacement."""
        if self.kernel is None or dn.shape != self.v.shape:
            raise ValueError("Build XC with response=True and supply a matching density")
        if self.nspin == 1:
            if not self.gga:
                return 2*self.kernel*dn
            return 2*gga_response(dn[0], _gradient(fft, dn[0]), self.grad[0], self.kernel,
                                  lambda flux: _divergence(fft, flux))[None]
        dv = _symmetric_product(self.kernel[0], dn)
        if self.gga:
            _, rs, ss = self.kernel
            a, b = self.grad
            x, y = [_gradient(fft, d) for d in dn]
            ds = np.stack((2*_dot(a, x), _dot(x, b)+_dot(a, y), 2*_dot(b, y)))
            rs = rs.reshape(*rs.shape[:-1], 2, 3)
            dv = dv + np.einsum("...ij,j...->i...", rs, ds)
            dvs = _symmetric_product(ss, ds) + np.einsum("...ij,i...->j...", rs, dn)
            for i, (f1, f2) in enumerate(zip(_flux(np.moveaxis(dvs, 0, -1), self.grad),
                                             _flux(self.vs, (x, y)))):
                dv[i] -= _divergence(fft, f1+f2)
        return 2*dv
