"""Periodic singlet and collinear LR-TDDFT in the Tamm–Dancoff approximation at fixed q."""
import argparse
from dataclasses import dataclass
from functools import cached_property
import json
from operator import index
from pathlib import Path
import re
import sys

import numpy as np

from abacus_io import require_core_free_pseudo, save_result
from linalg.parallel import root_call
from periodic.bloch import FourierGrid
from periodic.mesh import k_partners, reduced_coordinate
from ri.options import add_low_rank_argument, pbe0_fraction
from symbasis.options import Integrals, add_integral_arguments
from xc import derivatives_lda, gga_response, hse_derivatives, pbe_derivatives
from xc.core import CoreCharge
from xc.fields import LocalXC
from lr.periodic_orbitals import PeriodicOrbitals
from lr.solvers import SOLVERS, casida_roots


HYBRIDS = ("hf", "hse", "pbe0")
KERNELS = ("rpa", "lda", "pbe", *HYBRIDS)


@dataclass(frozen=True)
class TDARoots:
    sector: "FiniteQTDA"
    energies_ry: np.ndarray
    x: np.ndarray                 # (hole k, i, a) flattened in C order, then root
    residuals_ry: np.ndarray       # residuals in the space used by the eigensolver
    irrep_indices: np.ndarray | None = None

    def full_residuals(self):
        """Independently check every physical root with unfiltered exchange."""
        return np.array([np.linalg.norm(self.sector._apply_full(v) - e*v)
                         for v, e in zip(self.x.T, self.energies_ry)])

    @property
    def amplitudes(self):
        return self.x.T.reshape(len(self.energies_ry), *self.sector.gaps.shape)

    @property
    def spin_amplitudes(self):
        """One (root,k,occupied,empty) view per nonempty spin channel."""
        return {s: self.x[sl].T.reshape(len(self.energies_ry), *shape)
                for s, sl, _, _, shape in self.sector.spin_blocks}

    def to_stateid(self):
        if getattr(self.sector, "spin_blocks", None):
            raise ValueError("The stateid adapter requires scalar singlet amplitudes")
        from .stateid_adapter import to_stateid
        return to_stateid(self)

    def analyze(self, groups=None, **options):
        if getattr(self.sector, "spin_blocks", None):
            raise ValueError("The stateid adapter requires scalar singlet amplitudes")
        from .stateid_adapter import analyze
        return analyze(self, groups, **options)


class FiniteQTDA:
    """Singlet or longitudinal collinear TDA on pairs from k to k+q."""

    @classmethod
    def from_scf(cls, state, q, *, comm=None, **kwargs):
        return cls(PeriodicOrbitals.from_scf(state, comm=comm), q, **kwargs)

    def __init__(self, ground, q, *, kernel=None, nocc=None, nvirt=None, libxc=None, exx_symmetry=False,
                 symmetry_exchange="ao", symmetry_grid="ao", symmetry_memory_mib=1024, low_rank_exchange="off"):
        self.g = g = ground
        if getattr(g, "nspin", 1) == 4:
            raise ValueError("LR-TDDFT does not yet support spinor response kernels")
        q = np.asarray(q, float)
        if q.shape != (3,) or not np.isfinite(q).all():
            raise ValueError("q needs three finite reciprocal fractional coordinates")
        self.q = q - np.floor(q+0.5)
        self.partner = k_partners(g.k, g.weights, self.q)
        self.sqrtw = np.sqrt(g.weights)
        inp = g.input
        native_lr = inp["esolver_type"] in ("ks-lr", "lr")
        self.kernel = (kernel or (inp["xc_kernel"] if native_lr else g.functional)).lower()
        if self.kernel not in KERNELS:
            raise ValueError(f"Select a response kernel from {KERNELS}")
        if self.kernel in HYBRIDS and g.functional != self.kernel:
            raise ValueError("Use a matched hybrid ground state for exact exchange")
        if self.kernel in HYBRIDS and getattr(g, "nspin", 1) == 2:
            raise ValueError("Hybrid LR currently requires a closed shell")
        if exx_symmetry not in (False, True, "auto", "partners"):
            raise ValueError("Choose a boolean, 'auto' or 'partners' for exx_symmetry")
        self.integrals = Integrals(grid=symmetry_grid, exchange=symmetry_exchange, memory_mib=symmetry_memory_mib)
        if self.integrals.require_exchange and self.kernel not in HYBRIDS:
            raise ValueError("Projected exchange needs a hybrid kernel")
        if low_rank_exchange not in ("off", "all"):
            raise ValueError("Finite-Q TDA only accepts low_rank_exchange=off or all")
        self.low_rank = low_rank_exchange == "all"
        if self.low_rank and (exx_symmetry or symmetry_exchange != "ao"):
            raise ValueError("Choose either primitive low-rank exchange or exchange sector/irrep kernels")
        self.exx_symmetry = exx_symmetry
        self.exchange_stars = None
        self.alpha = 0.
        if self.kernel == "pbe0":
            self.alpha = pbe0_fraction(inp)
        elif self.kernel in ("hf", "hse"):
            self.alpha = float(inp["exx_erfc_alpha"] if self.kernel == "hse" else inp["exx_fock_alpha"])
        self.fft = FourierGrid(g.mesh, g.lattice, g.cutoff, self.q, domain=g.domain)
        self.fx = self.gga = self.exchange = self.xc = None
        self.spin_blocks = []
        if hasattr(g, "spin_density") and self.kernel in ("lda", "pbe"):
            gamma = FourierGrid(g.mesh, g.lattice, g.cutoff, np.zeros(3), domain=g.domain)
            rho = g.spin_density
            if g.nlcc:
                core = CoreCharge(gamma, abs(np.linalg.det(g.lattice)), g.upf, g.input["pseudo_rcut"])
                rho = rho + core.density(g.sites, g.species)/g.nspin
            self.xc = LocalXC(rho, gamma, self.kernel, libxc, response=True)

        def window(requested, name, available):
            if requested is not None:
                return index(requested)
            value = int(inp[name]) if native_lr else -1
            return value if value > 0 else available
        if getattr(g, "nspin", 1) == 2:
            gaps = []
            start = 0
            for s, n in enumerate(g.no):
                if not n:
                    continue
                no = window(nocc, "nocc", n)
                nv = window(nvirt, "nvirt", g.e.shape[-1]-n)
                if not 0 < no <= n or not 0 < nv <= g.e.shape[-1]-n:
                    raise ValueError("Transition window exceeds the available bands for a spin channel")
                occupied, empty = slice(n-no, n), slice(n, n+nv)
                delta = g.e[s, self.partner, None, empty]-g.e[s, :, occupied, None]
                self.spin_blocks.append((s, slice(start, start+delta.size), occupied, empty, delta.shape))
                start += delta.size
                gaps.append(delta.ravel())
            self.gaps = np.concatenate(gaps)
            return
        no = window(nocc, "nocc", g.no)
        nv = window(nvirt, "nvirt", g.e.shape[1]-g.no)
        if not 0 < no <= g.no or not 0 < nv <= g.e.shape[1]-g.no:
            raise ValueError("The transition window exceeds the occupied or empty KS bands")
        self.occ = slice(g.no-no, g.no)
        self.virt = slice(g.no, g.no+nv)
        self.gaps = g.e[self.partner, None, self.virt]-g.e[:, self.occ, None]
        if self.xc is None and self.kernel in ("lda", "pbe", "pbe0", "hse"):
            if not hasattr(g, "nlcc"):
                for path in g.upf:
                    require_core_free_pseudo(path)
            rho = g.density.reshape(self.fft.phase.shape)
            if self.kernel == "lda":
                _, self.fx = derivatives_lda(rho, libxc, order=2)
            else:
                gamma = FourierGrid(g.mesh, g.lattice, g.cutoff, np.zeros(3), domain=g.domain)
                if getattr(g, "nlcc", False):
                    core = CoreCharge(gamma, abs(np.linalg.det(g.lattice)), g.upf, g.input["pseudo_rcut"])
                    rho = rho + core.density(g.sites, g.species)
                self.grad0 = gamma.field((1j*gamma.g*gamma.keep[..., None])*gamma.spectrum(rho)[..., None]).real
                sigma = np.einsum("...i,...i->...", self.grad0, self.grad0)
                if self.kernel == "hse":
                    self.gga = hse_derivatives(rho, sigma, float(inp["exx_erfc_alpha"]), float(inp["exx_erfc_omega"]), libxc)
                else:
                    self.gga = pbe_derivatives(rho, sigma, libxc, alpha=self.alpha)
                self.ig = 1j*self.fft.g*self.fft.keep[..., None]
        if self.alpha:
            self.exchange = g.exchange

    def potential(self, density):
        """Hartree/adiabatic XC potential in Ry for a full Bloch transition density."""
        if self.spin_blocks:
            dn = np.asarray(density).reshape(2, *self.fft.phase.shape)
            fields = np.broadcast_to(self.fft.hartree(dn.sum(axis=0)).reshape(dn.shape[1:]), dn.shape)
            return fields if self.xc is None else fields + self.xc.apply(dn, self.fft)
        fft = self.fft
        spectrum = fft.spectrum(density)
        v = fft.field(2*fft.kernel*spectrum)
        if self.xc is not None:
            v += 2*self.xc.apply(density[None], fft)[0]
        if self.fx is not None:
            v += 4*self.fx*density
        if self.gga is not None:
            grad = fft.field(self.ig*spectrum[..., None])
            def divergence(flux):
                return fft.field(np.einsum("...i,...i->...", self.ig, fft.spectrum(flux)))
            v += 4*gga_response(density, grad, self.grad0, self.gga, divergence)
        return v

    def transition_matrix(self, x, occ, virt, spin=None):
        """Unweighted directed AO transition density at (k+Q,k)."""
        g = self.g
        c = g.c if spin is None else g.c[spin]
        # Electron on the left. X is stored in (hole, electron) order.
        return c[self.partner, :, virt] @ x.swapaxes(1, 2) @ c[:, :, occ].conj().swapaxes(1, 2)

    def _density(self, x, occ, virt, spin=None):
        p = self.transition_matrix(x, occ, virt, spin)
        return self.g.grid.density(p, self.sqrtw, self.q)

    def _project(self, field, occ, virt, spin=None):
        g = self.g
        c = g.c if spin is None else g.c[spin]
        v = g.grid.project(field, self.q)
        local = c[self.partner, :, virt].conj().swapaxes(1, 2) @ v @ c[:, :, occ]
        return self.sqrtw[:, None, None]*local.swapaxes(1, 2)

    @cached_property
    def symmetry(self):
        """Compute the scalar finite-Q sewings and small irreps once, in memory."""
        from lr.symmetry import TransitionSymmetry
        return TransitionSymmetry(self)

    @cached_property
    def grid_orbits(self):
        from symbasis.grid import GridOrbits
        return GridOrbits(self.g.domain, self.symmetry.operations, self.q)

    def irrep(self, label):
        """One matrix-free block in the ordering of symmetry.irreps."""
        from lr.irrep import IrrepBlock
        return IrrepBlock(self, label)

    def _exchange_action(self, x):
        if self.low_rank:
            return self.exchange.low_rank(x, self.partner, self.occ, self.virt, self.integrals.limit)
        return self.exchange.apply(x, self.partner, self.occ, self.virt)

    def _reduced_exchange(self, vectors, actions):
        from lr.exchange_stars import ExchangeStars
        if self.exchange_stars is None or self.exchange_stars.indices != tuple(actions):
            ex = self.exchange
            self.exchange_stars = ExchangeStars(self.symmetry, actions, ex.mesh,
                                                ex.cell_repeat(self.partner), self.g.comm)
        return self.exchange.reduced(vectors, self.partner, self.occ, self.virt,
                                     self.exchange_stars, actions)

    def transition_potential(self, vector):
        """Frozen Hartree/XC field for one TDA column, with a leading spin axis."""
        x = np.asarray(vector).reshape(self.gaps.shape)
        if self.spin_blocks:
            dn = np.zeros((2, self.fft.phase.size), complex)
            for s, sl, occ, virt, shape in self.spin_blocks:
                dn[s] = self._density(x[sl].reshape(shape), occ, virt, s)
            return self.potential(dn)
        dn = self._density(x, self.occ, self.virt)
        return self.potential(dn.reshape(self.fft.phase.shape))[None]

    def _scalar_local(self, x):
        return self._project(self.transition_potential(x)[0], self.occ, self.virt)

    def apply_block(self, vectors):
        """Apply independent columns, sharing EXX images only for a closed span."""
        vectors = np.asarray(vectors)
        if vectors.ndim != 2 or vectors.shape[0] != self.gaps.size or not vectors.shape[1]:
            raise ValueError("Expected a nonempty (transitions, columns) array")
        if not self.exx_symmetry or self.exchange is None:
            return np.column_stack([self.apply(v) for v in vectors.T])
        sym = self.symmetry
        actions = root_call(self.g.comm, lambda: sym.exchange_actions(vectors))
        return self._apply_reduced(vectors, actions)

    def _apply_reduced(self, vectors, actions):
        """The first n columns are requested. Other partners feed only EXX."""
        batch = vectors.T.reshape(-1, *self.gaps.shape)
        n = next(iter(actions.values())).shape[1]
        targets = batch[:n]
        local = np.array([self._scalar_local(x) for x in targets])
        local += self.alpha*self._reduced_exchange(batch, actions)
        return (self.gaps*targets+self.g.domain.sum(local)).reshape(n, -1).T

    def apply(self, vector):
        if self.exx_symmetry and self.exchange is not None:
            return self.apply_block(np.asarray(vector).reshape(-1, 1))[:, 0]
        return self._apply_full(vector)

    def _apply_full(self, vector):
        g = self.g
        x = np.asarray(vector).reshape(self.gaps.shape)
        if self.spin_blocks:
            fields = self.transition_potential(x)
            local = np.empty(x.size, complex)
            for s, sl, occ, virt, _ in self.spin_blocks:
                local[sl] = self._project(fields[s], occ, virt, s).ravel()
        else:
            local = self._scalar_local(x)
            if self.exchange is not None:
                local += self.alpha*self._exchange_action(x)
        return (self.gaps*x + g.domain.sum(local)).ravel()

    def solve(self, nroots=None, *, tol=1e-10, solver="iterative", symmetry=False, irreps=None,
              adaptive=True):
        """Solve the full space or selected blocks, keeping complete partners.

        Iterative symmetry solves expand only blocks that can contribute more
        low roots. Set adaptive=False for the fixed per-irrep root counts.
        """
        if symmetry or irreps is not None or self.integrals.enabled:
            from lr.irrep import solve_irreps
            return TDARoots(self, *solve_irreps(self, irreps, nroots, tol, solver, adaptive=adaptive))
        n = self.gaps.size
        count = min(n, 6) if nroots is None else index(nroots)
        if not 1 <= count <= n or not np.isfinite(tol) or tol <= 0:
            raise ValueError("Invalid root count or eigensolver tolerance")
        energies, x, residuals = casida_roots(self.apply, self.gaps, count, tol, comm=self.g.comm,
                                              dtype=complex, solver=solver)
        return TDARoots(self, energies, x, residuals)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", type=Path, help="Scalar ABACUS SCF directory or naolab SCF NPZ")
    cli.add_argument("--q", type=reduced_coordinate, nargs=3, required=True, metavar=("Q1", "Q2", "Q3"))
    cli.add_argument("--kernel", choices=KERNELS)
    cli.add_argument("--nocc", type=int)
    cli.add_argument("--nvirt", type=int)
    cli.add_argument("--nroots", type=int)
    cli.add_argument("--casida-solver", choices=SOLVERS, default="iterative")
    cli.add_argument("--tol", type=float, default=1e-10, help="Eigensolver tolerance in Ry")
    cli.add_argument("--libxc")
    cli.add_argument("--symmetry", action="store_true", help="Solve the nonempty little-group blocks")
    add_integral_arguments(cli)
    add_low_rank_argument(cli, forces=False)
    cli.add_argument("--irreps", type=int, nargs="+", help="Restrict to these zero-based small irrep indices")
    cli.add_argument("--no-adaptive", action="store_true",
                     help="Use fixed root counts in iterative small-irrep solves")
    cli.add_argument("--exx-symmetry", nargs="?", const="auto", choices=("auto", "partners"), default=False,
                     help="Reduce exchange outputs. With --symmetry, 'partners' forces the full little group")
    cli.add_argument("--output", type=Path, help="Save energies (Ry), normalized complex X and band/k indices")
    cli.add_argument("--stateid", type=Path, help="Write the little-group and exciton character report")
    cli.add_argument("--groups", nargs="+", help="One-based root groups, e.g. 1,2 3")
    # argparse otherwise treats a negative fraction (or negative scientific notation) as an option.
    argv = [f" {arg}" if re.fullmatch(r"-(?:\d+/\d+|[\d.]+[eE][+-]?\d+)", arg) else arg for arg in sys.argv[1:]]
    args = cli.parse_args(argv)
    if args.groups and not args.stateid:
        cli.error("--groups is used with --stateid")
    if args.stateid and args.output and args.stateid.resolve() == args.output.resolve():
        cli.error("Choose distinct paths for the spectrum and the character report")
    if args.case.is_file():
        with np.load(args.case, allow_pickle=False) as state:
            g = PeriodicOrbitals.from_scf(state)
    else:
        g = PeriodicOrbitals(args.case)
    if g.nspin != 1:
        cli.error("Use the Python interface for spin-resolved transitions")
    sector = FiniteQTDA(g, args.q, kernel=args.kernel, nocc=args.nocc, nvirt=args.nvirt,
                        libxc=args.libxc, exx_symmetry=args.exx_symmetry,
                        symmetry_exchange=args.symmetry_exchange, symmetry_grid=args.symmetry_grid,
                        symmetry_memory_mib=args.symmetry_memory_mib, low_rank_exchange=args.low_rank_exchange)
    roots = sector.solve(args.nroots, tol=args.tol, solver=args.casida_solver,
                         symmetry=args.symmetry, irreps=args.irreps, adaptive=not args.no_adaptive)
    def output():
        print(f"q = {sector.q}, {sector.kernel.upper()} singlet TDA, {sector.gaps.size} transitions")
        extra = {} if roots.irrep_indices is None else dict(irrep_indices=roots.irrep_indices)
        for i, (e, r) in enumerate(zip(roots.energies_ry, roots.residuals_ry), 1):
            label = "" if not extra else f"   irrep {roots.irrep_indices[i-1]}"
            print(f"{i:4d}  {e:.10f} Ry   residual {r:.2e} Ry{label}")
        if args.output:
            save_result(args.output, dict(q=sector.q, k=g.k, k_weights=g.weights, electron_k_indices=sector.partner,
                        kernel=sector.kernel, exx_alpha=sector.alpha,
                        occupied=np.arange(sector.occ.start, sector.occ.stop), virtual=np.arange(sector.virt.start, sector.virt.stop),
                        energies_ry=roots.energies_ry, amplitudes=roots.amplitudes, residuals_ry=roots.residuals_ry, **extra))
        if args.stateid:
            groups = [[int(x) for x in value.split(",")] for value in args.groups] if args.groups else None
            report = roots.analyze(groups)
            args.stateid.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
            print(f"Little co-group {report['little_co_group']}, order {report['little_group_order']} ({args.stateid})")
    root_call(g.comm, output)


if __name__ == "__main__":
    main()
