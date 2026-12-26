"""Insulating static Sternheimer response in a complete finite NAO basis."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse.linalg import LinearOperator

from linalg import solve_linear
from periodic.mesh import fft_indices, k_partners, same_q
from ri.options import check_mode
from symbasis.options import Integrals
from xc.core import CoreCharge
from .fields import IonicGrid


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


@dataclass
class _Source:
    rhs: np.ndarray
    overlap: np.ndarray
    moving: np.ndarray
    fixed: np.ndarray
    basis_density: np.ndarray
    ionic: np.ndarray
    core: object


class _RealSpace:
    """Isometry from time-reversal paired density matrices to real cell blocks."""
    def __init__(self, g):
        self.indices = fft_indices(g.k, g.period)
        self.shape = (*g.period, *g.p.shape[-2:])

    def encode(self, vector):
        cells = np.empty(self.shape, complex)
        cells[self.indices] = vector.reshape(-1, *self.shape[-2:])
        return np.fft.fftn(cells, axes=(0, 1, 2), norm="ortho").real.ravel()

    def decode(self, vector):
        cells = vector.reshape(self.shape)
        return np.fft.ifftn(cells, axes=(0, 1, 2), norm="ortho")[self.indices].ravel()


class WaveVector:
    def __init__(self, ground, q, *, real_gmres=True, little_group=(), symmetry_basis=False,
                 symmetry_grid="ao", symmetry_exchange="ao", symmetry_memory_mib=1024, low_rank_exchange=None,
                 symmetry_derivatives=False):
        q = np.asarray(q, float)
        if q.shape != (3,) or not np.all(np.isfinite(q)):
            raise ValueError("Supply three finite reciprocal fractional coordinates for q")
        self.q = q - np.floor(q + 0.5)
        self.g = ground
        if low_rank_exchange is None:
            low_rank_exchange = getattr(ground, "low_rank_exchange", "off")
        self.low_rank_exchange = check_mode(low_rank_exchange)
        self.integrals = Integrals(symmetry_grid, symmetry_exchange, symmetry_memory_mib)
        self.symmetry_basis = symmetry_basis or self.integrals.enabled
        self.symmetry_derivatives = symmetry_derivatives
        self.symmetry_info = {}
        if self.symmetry_basis or symmetry_derivatives:
            if ground.nspin != 1:
                raise ValueError("Symmetry-adapted DFPT requires scalar nspin=1")
            if self.integrals.require_exchange and not ground.alpha:
                raise ValueError("Projected DFPT exchange requires a hybrid functional")
            if not little_group:
                from .symmetry import _operations, image_q
                little_group = [op for op in _operations(ground)
                                if same_q(image_q(op, self.q), self.q, tol=1e-8)]
        self.little_group = little_group
        self.self_inverse = same_q(self.q, -self.q, tol=1e-10)
        # Closed-shell full-range exchange requires a full unshifted product mesh.
        self.real_gmres = real_gmres and ground.alpha and self.self_inverse
        self.partner = k_partners(ground.k, ground.weights, self.q)
        self.fft = IonicGrid(ground.mesh, ground.lattice, ground.cutoff, self.q)
        self.shells = self.fft.ionic_shells(ground.upf, ground.volume, ground.rcut)

        self.core = CoreCharge(self.fft, ground.volume, ground.upf, ground.rcut) if ground.nlcc else None

    @cached_property
    def derivative_operations(self):
        """Require tighter density covariance than for the final q-star average."""
        if not self.symmetry_derivatives:
            return ()
        from symbasis.force_orbits import closed_line, density_character
        ops = tuple(op for op in self.little_group if density_character(op, self.g.k, self.g.p))
        return ops if closed_line(ops) else ()

    @cached_property
    def exchange(self):
        from .exchange import ExchangeResponse
        return ExchangeResponse(self) if self.g.alpha else None

    def density(self, dp, *, real=False):
        if self.g.nchannels == 1 and dp.ndim == 3:
            return self.density(dp[None], real=real)[0]
        g = self.g
        return np.array([g.grid.density(block, g.weights, self.q, real=real) for block in g.charge_matrix(dp)])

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
        return g.ints.lift(g.grid.project(field, self.q))

    @cached_property
    def _basis_motion(self):
        """Accumulate all moving-AO sources in one gradient pass per q."""
        g = self.g
        if self.symmetry_derivatives:
            self.symmetry_info.update(symmetry_derivatives=True, derivative_grid_points=np.prod(g.mesh))
        if len(self.derivative_operations) > 1:
            from periodic.domain import GridDomain
            from symbasis.derivatives import basis_motion
            from symbasis.grid import GridOrbits
            orbits = GridOrbits(GridDomain(g.mesh), self.derivative_operations, self.q)
            self.symmetry_info["derivative_grid_points"] = orbits.count
            rho, ket = basis_motion(orbits, self.derivative_operations, self.q, g.grid.integrator,
                                    g.k, g.weights, g.p, g.v)
            return rho[None], g.local_ket if ket is None else ket[None]
        density = g.grid.basis_density([ch.p_charge for ch in g.channels], g.weights, self.q)
        return density, g.local_ket

    def response_potential(self, density, ionic, kb, core=0., *, real=False):
        if self.g.nchannels == 1 and density.ndim == 1:
            field, b = self.response_potential(density[None], ionic, kb, core, real=real)
            return field[0], b[0]
        field = self.response_field(density, ionic, core, real=real)
        return field, kb + np.array([self.project_field(v) for v in field])

    def response_field(self, density, ionic=0., core=0., *, real=False):
        """Shared Hartree field and coupled spin XC before potential projection."""
        g = self.g
        # Static displacements preserve time reversal in a nonmagnetic spinor
        # ground state. Only the charge responds, including for a complex q mode.
        dvxc = g.xc.apply((density+core/g.nchannels).reshape(g.xc.v.shape), self.fft)
        field = ionic + self.fft.hartree(density.sum(axis=0)) + dvxc.reshape(density.shape)
        return field.real if real else field

    @cached_property
    def response_space(self):
        from .adapted import ResponseSpace
        return ResponseSpace(self)

    @cached_property
    def _zero_overlap(self):
        return np.zeros_like(self.g.ints.s)

    def _induced(self, dp, exchange, *, real=False, fock=None):
        dn = self.normalize_response(self.density(dp, real=real))
        _, induced = self.response_potential(dn, 0., 0., real=real)
        if exchange is not None:
            if fock is None:
                fock = exchange(dp[0])
            induced[0] += fock
        response, _, _ = self._solve_channels(induced, self._zero_overlap)
        return response, fock

    def induced_response(self, dp):
        """Unfiltered complex AO action on one scalar density correction."""
        exchange = self.exchange.induced if self.exchange is not None else None
        return self._induced(dp[None], exchange)[0][0]

    def _screen(self, rhs, tol, atom, axis, initial=None):
        """Solve for dP, returning the induced exchange at the accepted iterate."""
        iterations = []
        last = result = fock = None

        def matvec(x, exchange, real=False):
            nonlocal last, result, fock
            # SciPy, the true-residual check and final assembly use the same x.
            # Own a copy since GMRES can overwrite a work vector in place.
            same = last is not None and exchange == last[0] and np.array_equal(x, last[1])
            if same and real == last[2]:
                return result.copy()
            dp = x.reshape(rhs.shape)
            # For a change of grid arithmetic only, reuse the exchange.
            response, fock = self._induced(dp, exchange, real=real, fock=fock if same else None)
            last = exchange, x.copy(), real
            result = (dp - response).ravel()
            return result.copy()

        def gmres(exchange, initial, space=None):
            def action(y):
                if space is None:
                    return matvec(y, exchange)
                return space.encode(matvec(space.decode(y), exchange, real=True))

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
        if initial is not None:
            x = initial.ravel()
            if np.linalg.norm(matvec(x, exchange)-b) > limit:
                x = gmres(exchange, x)
            return x.reshape(rhs.shape), fock, len(iterations)
        if self.little_group and self.exchange is not None and self.low_rank_exchange != "all":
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
        return next(self.solve_many([(atom, axis)], tol))

    def solve_many(self, directions, tol=1e-9):
        """Share one reduced operator across the supplied Cartesian sources."""
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("Response tolerance must be positive and finite")
        if not self.symmetry_basis:
            for atom, axis in directions:
                yield self._finish(atom, axis, self._source(atom, axis), tol)
            return
        from .adapted import screen
        directions = list(directions)
        if not directions:
            return
        sources = [self._source(atom, axis) for atom, axis in directions]
        rows = [3*atom+axis for atom, axis in directions]
        initial, counts = screen(self, rows, [s.rhs for s in sources], tol)
        for i, (atom, axis) in enumerate(directions):
            response = self._finish(atom, axis, sources[i], tol, initial[i])
            self.symmetry_info["response_refinements"][i] = response.iterations
            response.iterations += int(counts[i])
            yield response

    def _source(self, atom, axis):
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
        return _Source(rhs, s, moving, fixed, basis_density, ionic, dc)

    def _finish(self, atom, axis, source, tol, initial=None):
        g = self.g
        try:
            dp, fock, iterations = self._screen(source.rhs, tol, atom, axis, initial)
        except RuntimeError as error:
            raise RuntimeError(f"Screening failed for atom {atom}, direction {axis}: {error}") from error
        n = self.normalize_response(source.basis_density + self.density(dp))
        field, b = self.response_potential(n, source.ionic, source.fixed, source.core)
        if fock is not None:
            b[0] += fock
        updated, dw, eq_error = self._solve_channels(source.moving + b, source.overlap, check=True)
        dm_error = np.max(abs(updated-dp))
        n_error = np.max(abs(self.normalize_response(self.density(updated-dp))))
        if dm_error > 5*tol*(1+np.linalg.norm(dp)) or n_error > 5*tol*(1+np.linalg.norm(n)):
            raise RuntimeError(f"Inconsistent density response: max |ΔP|={dm_error}, max |Δn|={n_error}")
        if eq_error > max(5*tol, 20*g.ks_error)*(1+np.linalg.norm(source.moving+b)):
            raise RuntimeError(f"Projected Sternheimer residual {eq_error:.3g} Ry/Bohr exceeds the ground-state accuracy")
        vertex = [ch.c[self.partner].conj().transpose(0, 2, 1) @ block @ ch.c
                  for ch, block in zip(g.channels, b)]
        return Response(g.pack(vertex), g.pack(dp), g.pack(dw), g.pack(n), g.pack(field),
                        iterations, n_error, dm_error, eq_error)
