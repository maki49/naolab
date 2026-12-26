"""Adiabatic excitonic polarons on a full, common Q and q mesh (energies in Ry)."""
from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh

from periodic.mesh import k_partners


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

    Optional quadratic_ry[q,p,nu,mu,Q,m,n] transfers q+p and includes the
    Taylor factor 1/2. All momenta use the same mesh. Without eigenvectors
    the phonon gauge must already pair each -q mode with its conjugate at q.
    Zero energies are placeholders for excluded modes and require zero coupling.
    """

    def __init__(self, q, energies_ry, phonon_ry, coupling_ry, *, quadratic_ry=None,
                 eigenvectors=None, masses_u=None):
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
        self.quadratic_ry = None if quadratic_ry is None else np.asarray(quadratic_ry, complex)
        self._check_pairs()
        if self.quadratic_ry is not None:
            self._check_quadratic()

    def _check_pairs(self):
        """Allow independent phases and unitary rotations within degenerate modes."""
        w, G, e = self.phonon_ry, self.coupling_ry, self.eigenvectors
        identity = np.eye(w.shape[1])
        # e(-q) = e(q)* U(q). For a real displacement B(q)* = U(q) B(-q).
        self._rotation = (np.broadcast_to(identity, (len(w), *identity.shape)) if e is None
                          else e.transpose(0, 2, 1) @ e[self.minus])
        for i, j in enumerate(self.minus):
            if j < i:
                continue
            U = self._rotation[i]
            if (not np.allclose(U.conj().T @ U, identity, atol=1e-7, rtol=0)
                    or not np.allclose(w[i, :, None]*U, U*w[j], atol=1e-8, rtol=1e-6)):
                raise ValueError(f"Incompatible phonon modes at q and -q for {self.q[i]}")
            reverse = G[j][:, self.plus[i]].swapaxes(-2, -1)
            expected = np.tensordot(U.T, G[i].conj(), axes=1)
            if not np.allclose(reverse, expected, atol=1e-8, rtol=1e-6):
                raise ValueError(f"Exciton-phonon coupling violates reciprocity at {self.q[i]}")

    def _check_quadratic(self):
        w, G2 = self.phonon_ry, self.quadratic_ry
        N, nm = w.shape
        ns = self.energies_ry.shape[1]
        if G2.shape != (N, N, nm, nm, N, ns, ns) or not np.isfinite(G2).all():
            raise ValueError("Expected finite quadratic_ry[q,p,nu,mu,Q,m,n]")
        for i in range(N):
            for j in range(i, N):
                block = G2[i, j]
                if np.any(block[w[i] == 0]) or np.any(block[:, w[j] == 0]):
                    raise ValueError("A zero-frequency mode has nonzero quadratic coupling")
                if not np.allclose(block, G2[j, i].swapaxes(0, 1), atol=1e-9, rtol=1e-7):
                    raise ValueError("Quadratic coupling violates phonon exchange symmetry")
                final = self.plus[self.plus[i, j]]
                reverse = G2[self.minus[i], self.minus[j]][:, :, final].swapaxes(-2, -1)
                expected = np.einsum("va,ub,vuimn->abimn", self._rotation[i], self._rotation[j],
                                     block.conj(), optimize=True)
                if not np.allclose(reverse, expected, atol=1e-8, rtol=1e-6):
                    raise ValueError(f"Quadratic coupling violates reciprocity at {self.q[i]}, {self.q[j]}")

    def check_distortion(self, b):
        """Validate a static real distortion, including mode phases at opposite q."""
        b = np.asarray(b, complex)
        if b.shape != self.phonon_ry.shape or not np.isfinite(b).all() or np.any(b[self.phonon_ry == 0]):
            raise ValueError("Expected finite b[q,nu] vanishing on excluded modes")
        u = b if self.eigenvectors is None else np.einsum("qiv,qv->qi", self.eigenvectors, b)
        if not np.allclose(u[self.minus], u.conj(), atol=1e-7, rtol=1e-6):
            raise ValueError("Complex distortion, check the q and -q mode gauges")
        return b

    def _lattice(self, a, b):
        """Minimize at fixed a. Check the force at the preceding distortion b."""
        # a = A/sqrt(N) absorbs the factor 1/N in Dai et al. Eq. (8).
        force = np.einsum("qim,qvimn,in->qv", a[self.plus].conj(), self.coupling_ry, a,
                          optimize=True).conj()
        w = self.phonon_ry
        active = w > 0
        target = np.zeros_like(force)
        if self.quadratic_ry is None or not active.any():
            np.divide(force, w, out=target, where=active)
            return target, np.max(abs(w*b-force))

        # H = <G2> is symmetric. If B* = P B, the Hessian acting on B is
        # diag(w) + 4/N P^dagger H. P pairs opposite q and rotates modes.
        H = np.einsum("qpim,qpvuimn,in->qvpu", a[self.plus[self.plus]].conj(),
                      self.quadratic_ry, a, optimize=True)
        K = np.einsum("qvx,qxpu->qvpu", self._rotation.conj(), H[self.minus], optimize=True)
        K = K[active][:, active]
        K = np.diag(w[active]) + (2/len(w))*(K + K.conj().T)
        rhs = force[active]
        try:
            target[active] = cho_solve(cho_factor(K), rhs)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Excited-state lattice Hessian is not positive definite "
                             f"on the retained modes (minimum eigenvalue {np.linalg.eigvalsh(K)[0]:.4g} Ry)") from exc
        residual = max(np.max(abs(K @ x[active]-rhs)) for x in (b, target))
        return target, residual

    def _operator(self, blocks):
        """Assemble blocks[transfer,Q,m,n] and remove roundoff asymmetry."""
        N = len(self.q)
        v = np.empty_like(blocks)
        v[self.plus, np.arange(N)] = blocks
        size = self.energies_ry.size
        v = v.transpose(0, 2, 1, 3).reshape(size, size)
        return (v + v.conj().T)/2

    def _potentials(self, b):
        """Linear and quadratic terms at B, with displacement coefficient -2B/N."""
        x = -2/len(self.q) * b
        blocks = np.einsum("qv,qvimn->qimn", x, self.coupling_ry)
        linear = self._operator(blocks)
        if self.quadratic_ry is None:
            return linear, 0.
        pairs = np.einsum("qv,pu,qpvuimn->qpimn", x, x, self.quadratic_ry, optimize=True)
        blocks.fill(0)
        np.add.at(blocks, self.plus, pairs)
        return linear, self._operator(blocks)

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
        b, _ = self._lattice(a/norm, np.zeros_like(self.phonon_ry))
        bare = np.diag(E.ravel())
        for step in range(1, maxiter+1):
            _, vectors = eigh(bare + sum(self._potentials(b)), subset_by_index=(0, 0))
            a = vectors[:, 0].reshape(E.shape)
            target, residual = self._lattice(a, b)
            delta = target - b
            if residual <= tol:
                mode = self.phonon_ry * abs(target)**2 / len(E)
                # Check the returned pair, not just the preceding linear eigensolve.
                ha = (bare + sum(self._potentials(target))) @ a.ravel()
                vertical = np.vdot(a.ravel(), ha).real
                energy = float(vertical + mode.sum())
                error = ha - vertical*a.ravel()
                residual = max(residual, np.linalg.norm(error))
                if residual <= tol:
                    self.check_distortion(target)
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
        v1, v2 = self._potentials(b)
        gaps = np.array([eigh(bare + x*v1 + x**2*v2, eigvals_only=True, subset_by_index=(0, nroots-1))
                         for x in scales])
        return ground, ground[:, None] + gaps
