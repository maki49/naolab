"""Adiabatic excitonic polarons on a full, common Q and q mesh (energies in Ry)."""
from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.linalg import eigh

from bloch import k_partners


def _real(values, name):
    x = np.asarray(values)
    if x.dtype.kind not in "fiu" or not np.isfinite(x).all():
        raise ValueError(f"Expected real finite {name}")
    return x.astype(float, copy=False)


@dataclass(frozen=True)
class STEResult:
    """Unit-normalized a[Q,n] and Dai et al. B[q,nu] in the input phonon gauge."""
    a: np.ndarray
    b: np.ndarray
    energy_ry: float
    free_ry: float
    mode_energy_ry: np.ndarray
    residual_ry: float
    iterations: int

    @property
    def distortion_ry(self):
        return float(self.mode_energy_ry.sum())

    @property
    def formation_ry(self):
        """Signed energy change relative to the lowest free exciton."""
        return self.energy_ry - self.free_ry

    @property
    def emission_ry(self):
        """Vertical transition energy to the ground state at the distorted geometry."""
        return self.energy_ry - self.distortion_ry

    def stokes_shift_ry(self, absorption_ry):
        """Specify the absorption energy explicitly, including any bright-dark splitting."""
        return float(_real(absorption_ry, "absorption energy")) - self.emission_ry


class STEModel:
    """E[Q,n], w[q,nu] and G[q,nu,Q,m,n], with m at Q+q and n at Q.

    Both momentum axes use the same fractional coordinates. Without eigenvectors
    the phonon gauge must already pair each -q mode with its conjugate at q.
    Zero energies are placeholders for excluded modes and require zero coupling.
    """

    def __init__(self, q, energies_ry, phonon_ry, coupling_ry, *, eigenvectors=None, masses_u=None):
        self.q = _real(q, "momenta")
        self.energies_ry = E = _real(energies_ry, "exciton energies")
        self.phonon_ry = w = _real(phonon_ry, "phonon energies")
        self.coupling_ry = G = np.asarray(coupling_ry, complex)
        if E.ndim != 2 or not E.size or self.q.shape != (len(E), 3):
            raise ValueError("Expected q[N,3] and exciton energies[N,nroots]")
        N, ns = E.shape
        if w.ndim != 2 or len(w) != N or not w.size or np.any(w < 0):
            raise ValueError("Expected nonnegative phonon energies[N,nmodes]")
        if G.shape != (*w.shape, N, ns, ns) or not np.isfinite(G).all():
            raise ValueError("Expected finite G[q,nu,Q,m,n]")
        if np.any(G[w == 0]):
            raise ValueError("A zero-frequency mode has nonzero coupling")
        weights = np.full(N, 1/N)
        self.plus = np.array([k_partners(self.q, weights, p) for p in self.q])
        self.eigenvectors = self.masses_u = None
        if eigenvectors is not None or masses_u is not None:
            e = np.asarray(eigenvectors, complex)
            masses = _real(masses_u, "masses")
            if (masses.ndim != 1 or np.any(masses <= 0) or e.shape != (N, 3*len(masses), w.shape[1])
                    or not np.allclose(e.conj().swapaxes(1, 2) @ e, np.eye(w.shape[1]), atol=1e-8, rtol=0)):
                raise ValueError("Expected masses_u[atom] and orthonormal eigenvectors[q,3*atom,nu]")
            self.masses_u, self.eigenvectors = masses, e
        gamma = np.argmin(np.linalg.norm(self.q-np.rint(self.q), axis=1))
        self.minus = np.argmax(self.plus == gamma, axis=1)
        self._check_pairs()

    def _check_pairs(self):
        """Allow independent phases and unitary rotations within degenerate modes."""
        w, G, e = self.phonon_ry, self.coupling_ry, self.eigenvectors
        for i, j in enumerate(self.minus):
            if j < i:
                continue
            # e(-q) = e(q)* U. The same U rotates the phonon index of G.
            U = np.eye(w.shape[1]) if e is None else e[i].T @ e[j]
            if (not np.allclose(U.conj().T @ U, np.eye(len(U)), atol=1e-7, rtol=0)
                    or not np.allclose(w[i, :, None]*U, U*w[j], atol=1e-8, rtol=1e-6)):
                raise ValueError(f"Incompatible phonon modes at q and -q for {self.q[i]}")
            reverse = G[j][:, self.plus[i]].swapaxes(-2, -1)
            expected = np.tensordot(U.T, G[i].conj(), axes=1)
            if not np.allclose(reverse, expected, atol=1e-8, rtol=1e-6):
                raise ValueError(f"Exciton-phonon coupling violates reciprocity at {self.q[i]}")

    def check_distortion(self, b):
        """Validate a static real distortion, including mode phases at opposite q."""
        b = np.asarray(b, complex)
        if b.shape != self.phonon_ry.shape or not np.isfinite(b).all() or np.any(b[self.phonon_ry == 0]):
            raise ValueError("Expected finite b[q,nu] vanishing on excluded modes")
        u = b if self.eigenvectors is None else np.einsum("qiv,qv->qi", self.eigenvectors, b)
        if not np.allclose(u[self.minus], u.conj(), atol=1e-7, rtol=1e-6):
            raise ValueError("Complex distortion, check the q and -q mode gauges")
        return b

    def _lattice(self, a):
        # a = A/sqrt(N) absorbs the factor 1/N in Dai et al. Eq. (8).
        source = np.einsum("qim,qvimn,in->qv", a[self.plus].conj(), self.coupling_ry, a,
                           optimize=True)
        w = self.phonon_ry
        return np.divide(source.conj(), w, out=np.zeros_like(source), where=w > 0)

    def _potential(self, b):
        N = len(self.q)
        blocks = np.einsum("qv,qvimn->qimn", b, self.coupling_ry)
        v = np.empty_like(blocks)
        v[self.plus, np.arange(N)] = blocks
        size = self.energies_ry.size
        v = v.transpose(0, 2, 1, 3).reshape(size, size)
        return -(v + v.conj().T)/N

    def solve(self, initial=None, *, mixing=1., tol=1e-10, maxiter=500):
        """Alternate the static lattice and lowest electronic state, mixing B.

        The default seed combines the lowest root at every Q coherently. Compare
        other initial[Q,n] for competing minima. tol bounds residuals in Ry.
        """
        if not 0 < mixing <= 1 or not 0 < tol < np.inf or index(maxiter) < 1:
            raise ValueError("Require 0 < mixing <= 1, positive tol and maxiter")
        E = self.energies_ry
        if initial is None:
            initial = np.zeros_like(E)
            initial[np.arange(len(E)), E.argmin(axis=1)] = 1.
        a = np.asarray(initial, complex)
        norm = np.linalg.norm(a)
        if a.shape != E.shape or not 0 < norm < np.inf:
            raise ValueError("Supply a finite nonzero initial[Q,n]")
        b = self._lattice(a/norm)
        bare = np.diag(E.ravel())
        for step in range(1, maxiter+1):
            _, vectors = eigh(bare + self._potential(b), subset_by_index=(0, 0))
            a = vectors[:, 0].reshape(E.shape)
            target = self._lattice(a)
            delta = target - b
            residual = np.max(abs(delta)*self.phonon_ry)
            if residual <= tol:
                mode = self.phonon_ry * abs(target)**2 / len(E)
                energy = float(np.sum(E*abs(a)**2) - mode.sum())
                vertical = energy - mode.sum()
                # Check the returned pair, not just the preceding linear eigensolve.
                error = (bare + self._potential(target)) @ a.ravel() - vertical*a.ravel()
                residual = max(residual, np.linalg.norm(error))
                if residual <= tol:
                    return STEResult(a, target, energy, float(E.min()), mode, float(residual), step)
            b += mixing*delta
        raise RuntimeError(f"STE did not converge in {maxiter} iterations (residual {residual:.3g} Ry)")

    def energy_surface(self, b, scales, *, nroots=1):
        """Ground and adiabatic excited energies (Ry) along scaled distortions b."""
        scales = _real(scales, "distortion scales")
        b = self.check_distortion(b)
        if scales.ndim != 1 or not scales.size or not 1 <= index(nroots) <= self.energies_ry.size:
            raise ValueError("Supply a vector of scales and a valid number of roots")
        ground = scales**2 * (self.phonon_ry * abs(b)**2).sum()/len(self.q)
        bare = np.diag(self.energies_ry.ravel())
        v = self._potential(b)
        gaps = np.array([eigh(bare + x*v, eigvals_only=True, subset_by_index=(0, nroots-1))
                         for x in scales])
        return ground, ground[:, None] + gaps
