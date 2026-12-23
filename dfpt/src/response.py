"""Insulating static Sternheimer response in a complete finite NAO basis."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse.linalg import LinearOperator

from ao import bloch_tiles, density_pair, project_field
from bloch import k_partners
from linalg import solve_linear
from xc.core import CoreCharge
from .fields import FourierGrid


@dataclass
class Response:
    """Only collinear spin has a channel axis. Spinor dp and dw have spin-major AO axes."""
    D: np.ndarray                # (k, final band m, initial band n), Ry/Bohr
    dp: np.ndarray               # (k, final AO, initial AO)
    dw: np.ndarray               # energy-weighted density matrix, Ry/Bohr
    density: np.ndarray          # full quasi-periodic response on the primitive grid
    field: np.ndarray            # full local screened perturbation, Ry/Bohr
    iterations: int
    density_residual: float
    dm_residual: float
    sternheimer_residual: float


def sternheimer(ground, partner, h, s, *, check_residual=False):
    """Projected forward and adjoint solves; the occupied gauge is eliminated in P and W."""
    g = ground
    p = np.empty_like(h)
    w = np.empty_like(h)
    residual = 0.
    if not g.no:
        return np.zeros_like(h), np.zeros_like(h), residual
    degeneracy = getattr(g, "degeneracy", 2)
    for k, K in enumerate(partner):
        ck, cK = g.c[k], g.c[K]
        ek, eK = g.e[k], g.e[K]
        u = g.no
        hm = cK.conj().T @ h[k] @ ck
        sm = cK.conj().T @ s[k] @ ck
        rhs = hm[u:, :u] - sm[u:, :u]*ek[:u]
        gap = ek[None, :u] - eK[u:, None]
        x = rhs / gap
        # This is the adjoint of the -q solve; h and s occur linearly.
        rhs_left = hm[:u, u:] - eK[:u, None]*sm[:u, u:]
        gap_left = eK[:u, None] - ek[None, u:]
        y = rhs_left / gap_left
        ok, oK = ck[:, :u], cK[:, :u]
        right = cK[:, u:] @ x
        left = y @ ck[:, u:].conj().T
        if check_residual:
            # Evaluate the original AO equations with the replayed H0 and S0.
            # Projection removes the occupied-space Lagrange multipliers.
            right_eq = (g.h[K] @ right + h[k] @ ok
                        - (g.ints.s[K] @ right + s[k] @ ok)*ek[:u])
            left_eq = (left @ g.h[k] + oK.conj().T @ h[k]
                       - eK[:u, None]*(left @ g.ints.s[k] + oK.conj().T @ s[k]))
            residual = max(residual, np.max(abs(cK[:, u:].conj().T @ right_eq)),
                           np.max(abs(left_eq @ ck[:, u:])))
        soo = sm[:u, :u]
        p[k] = degeneracy*((right - oK @ soo) @ ok.conj().T + oK @ left)
        woo = hm[:u, :u] - (eK[:u, None]+ek[None, :u])*soo
        w[k] = degeneracy*((right*ek[:u] + oK @ woo) @ ok.conj().T + (oK*eK[:u]) @ left)
    return p, w, residual


class _RealSpace:
    """Isometry from time-reversal paired density matrices to real cell blocks."""
    def __init__(self, g):
        self.indices = tuple(np.rint(g.k*g.period).astype(int).T % g.period[:, None])
        self.shape = (*g.period, *g.p.shape[-2:])

    def encode(self, vector):
        cells = np.empty(self.shape, complex)
        cells[self.indices] = vector.reshape(-1, *self.shape[-2:])
        return np.fft.fftn(cells, axes=(0, 1, 2), norm="ortho").real.ravel()

    def decode(self, vector):
        cells = vector.reshape(self.shape)
        return np.fft.ifftn(cells, axes=(0, 1, 2), norm="ortho")[self.indices].ravel()


class WaveVector:
    def __init__(self, ground, q, *, real_gmres=True, little_group=()):
        q = np.asarray(q, float)
        if q.shape != (3,) or not np.all(np.isfinite(q)):
            raise ValueError("Supply three finite reciprocal fractional coordinates for q")
        self.q = q - np.floor(q + 0.5)
        self.g = ground
        self.little_group = little_group
        self.self_inverse = np.max(abs(2*self.q-np.rint(2*self.q))) < 1e-10
        # Closed-shell full-range exchange requires a full unshifted product mesh.
        self.real_gmres = real_gmres and ground.alpha and self.self_inverse
        self.partner = k_partners(ground.k, ground.weights, self.q)
        self.fft = FourierGrid(ground.mesh, ground.lattice, ground.cutoff, self.q)
        self.shells = self.fft.ionic_shells(ground.upf, ground.volume, ground.rcut)

        self.core = CoreCharge(self.fft, ground.volume, ground.upf, ground.rcut) if ground.nlcc else None

    @cached_property
    def exchange(self):
        from .exchange import ExchangeResponse
        return ExchangeResponse(self) if self.g.alpha else None

    def density(self, dp):
        if self.g.nchannels == 1 and dp.ndim == 3:
            return self.density(dp[None])[0]
        g = self.g
        return np.array([sum(g.weights[k]*density_pair(g.chi[K], block[k], g.chi[k])
                             for k, K in enumerate(self.partner)) for block in g.charge_matrix(dp)])

    def normalize_response(self, density):
        if self.g.nchannels == 1 and density.ndim == 1:
            return self.normalize_response(density[None])[0]
        result = np.empty_like(density)
        for i, ch in enumerate(self.g.channels):
            result[i] = ch.norm*density[i]
            if ch.ne and np.max(abs(self.q)) < 1e-12:
                result[i] -= ch.rho*(self.g.dv*result[i].sum()/ch.ne)
        return result

    def _solve_channels(self, h, s, *, check=False):
        results = [sternheimer(ch, self.partner, block, s, check_residual=check)
                   for ch, block in zip(self.g.channels, h)]
        dp, dw, residual = zip(*results)
        return np.stack(dp), np.stack(dw), max(residual)

    def project_field(self, field):
        g = self.g
        local = np.array([project_field(g.chi[K], field, g.chi[k], g.dv) for k, K in enumerate(self.partner)])
        return g.ints.lift(local)

    @cached_property
    def _basis_motion(self):
        """Accumulate all moving-AO sources in one gradient pass per q."""
        from pyabacus.ModuleGint import GridIntegrator

        g = self.g
        nk, nr, nao = g.chi.shape
        grid = GridIntegrator(g.lattice, g.sites, g.species, g.basis, g.mesh)
        density = np.zeros((g.nchannels, len(g.sites), 3, nr), complex)
        ket = np.zeros((g.nchannels, nk, 3, nao, nao), complex)
        for points, chi, grad in bloch_tiles(grid, g.k, gradients=True):
            for i, ch in enumerate(g.channels):
                # P_charge is Hermitian. The two moving endpoints carry
                # different Bloch phases but the same atomic displacement.
                occupied = chi @ ch.p_charge
                for k, K in enumerate(self.partner):
                    pair = grad[K]*occupied[k].conj() + occupied[K]*grad[k].conj()
                    by_atom = np.add.reduceat(pair, g.ints.offsets[:-1], axis=-1)
                    density[i, :, :, points] -= g.weights[k]*by_atom.transpose(2, 0, 1)
                    # Store <chi_k|v| -grad chi_k>. Its adjoint gives the bra term.
                    bra = chi[k].conj().T * ch.v[points]
                    ket[i, k] -= g.dv*(bra @ grad[k])
        return density, ket

    def response_potential(self, density, ionic, kb, core=0.):
        """Shared Hartree field and coupled spin XC, with the prescribed moving core only once."""
        g = self.g
        if g.nchannels == 1 and density.ndim == 1:
            field, b = self.response_potential(density[None], ionic, kb, core)
            return field[0], b[0]
        # Static displacements preserve time reversal in a nonmagnetic spinor
        # ground state. Only the charge responds, including for a complex q mode.
        dvxc = g.xc.apply((density+core/g.nchannels).reshape(g.xc.v.shape), self.fft)
        field = ionic + self.fft.hartree(density.sum(axis=0)) + dvxc.reshape(density.shape)
        return field, kb + np.array([self.project_field(v) for v in field])

    def _screen(self, rhs, tol, atom, axis):
        """Solve for dP, returning the induced exchange at the accepted iterate."""
        zero = np.zeros_like(self.g.ints.s)
        iterations = []
        last = result = fock = None

        def matvec(x, exchange):
            nonlocal last, result, fock
            # SciPy, the true-residual check and final assembly use the same x.
            # Own a copy since GMRES can overwrite a work vector in place.
            if last is not None and exchange == last[0] and np.array_equal(x, last[1]):
                return result.copy()
            dp = x.reshape(rhs.shape)
            dn = self.normalize_response(self.density(dp))
            _, induced = self.response_potential(dn, 0., 0.)
            if exchange is not None:
                fock = exchange(dp[0])
                induced[0] += fock
            response, _, _ = self._solve_channels(induced, zero)
            last = exchange, x.copy()
            result = (dp - response).ravel()
            return result.copy()

        def gmres(exchange, initial, space=None):
            def action(y):
                if space is None:
                    return matvec(y, exchange)
                return space.encode(matvec(space.decode(y), exchange))

            b = rhs.ravel()
            if space is not None:
                b, initial = space.encode(b), space.encode(initial)
            op = LinearOperator((b.size, b.size), matvec=action, dtype=b.dtype)
            y = solve_linear(op, b, method="gmres", initial_guess=initial,
                             tol=tol, atol=tol*1e-3, callback=iterations.append)
            return y if space is None else space.decode(y)

        b = rhs.ravel()
        x = np.zeros_like(b)
        exchange = self.exchange.induced if self.exchange is not None else None
        space = _RealSpace(self.g) if self.real_gmres else None
        full = self.exchange.real_induced if self.real_gmres else exchange
        limit = tol*max(np.linalg.norm(b), 1e-3)*(1+1e-8)
        # Projected operators are used only inside GMRES. Accept a solution
        # only after testing all output sectors in the complex equation.
        if self.little_group and self.exchange is not None:
            reduced = self.exchange.reduced_action(self, atom, axis)
            x = gmres(reduced, x, space)
            if np.linalg.norm(matvec(x, full)-b) <= limit:
                return x.reshape(rhs.shape), fock, len(iterations)
        if space is not None:
            x = gmres(full, x, space)
            if np.linalg.norm(matvec(x, full)-b) <= limit:
                return x.reshape(rhs.shape), fock, len(iterations)
        x = gmres(exchange, x)
        return x.reshape(rhs.shape), fock, len(iterations)

    def solve(self, atom, axis, tol=1e-9):
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("Response tolerance must be positive and finite")
        g = self.g
        if not (0 <= atom < len(g.sites) and 0 <= axis < 3):
            raise IndexError("Atom or Cartesian direction out of range")
        mask = g.ints.atoms == atom
        ionic = self.fft.ionic_derivative(self.shells[g.species[atom]], g.sites[atom], axis)
        s = np.empty_like(g.ints.s)
        fixed = np.empty_like(s)
        moving = np.empty((g.nchannels, *s.shape), complex)
        density, ket = self._basis_motion
        basis_density = density[:, atom, axis]
        dc = 0.
        if self.core is not None:
            dc = self.core.derivative(g.sites[atom], g.species[atom], axis).ravel()
        for k, K in enumerate(self.partner):
            s[k], core, fixed[k] = g.ints.derivative(k, K, atom, axis)
            for i in range(g.nchannels):
                local = (ket[i, k, axis]*mask).conj().T + ket[i, K, axis]*mask
                moving[i, k] = core - fixed[k] + g.ints.lift(local)
        if self.exchange is not None:
            total, external = self.exchange.explicit(atom, axis)
            moving[0] += external
            fixed += total - external
        n0 = self.normalize_response(basis_density)
        _, b0 = self.response_potential(n0, ionic, fixed, dc)
        rhs, _, _ = self._solve_channels(moving+b0, s)
        try:
            dp, fock, iterations = self._screen(rhs, tol, atom, axis)
        except RuntimeError as error:
            raise RuntimeError(f"Screening failed for atom {atom}, direction {axis}: {error}") from error
        n = self.normalize_response(basis_density + self.density(dp))
        field, b = self.response_potential(n, ionic, fixed, dc)
        if fock is not None:
            b[0] += fock
        updated, dw, eq_error = self._solve_channels(moving + b, s, check=True)
        dm_error = np.max(abs(updated-dp))
        n_error = np.max(abs(self.normalize_response(self.density(updated-dp))))
        if dm_error > 5*tol*(1+np.linalg.norm(dp)) or n_error > 5*tol*(1+np.linalg.norm(n)):
            raise RuntimeError(f"Inconsistent density response: max |ΔP|={dm_error}, max |Δn|={n_error}")
        if eq_error > max(5*tol, 20*g.ks_error)*(1+np.linalg.norm(moving+b)):
            raise RuntimeError(f"Projected Sternheimer residual {eq_error:.3g} Ry/Bohr exceeds the ground-state accuracy")
        vertex = [ch.c[self.partner].conj().transpose(0, 2, 1) @ block @ ch.c
                  for ch, block in zip(g.channels, b)]
        return Response(g.pack(vertex), g.pack(dp), g.pack(dw), g.pack(n), g.pack(field),
                        iterations, n_error, dm_error, eq_error)
