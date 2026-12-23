"""Periodic singlet and collinear LR-TDDFT in the Tamm–Dancoff approximation at fixed q."""
import argparse
from dataclasses import dataclass
import json
from operator import index
from pathlib import Path
import re
import sys

import numpy as np

from abacus_io import require_core_free_pseudo, save_result
from ao import project_field
from ao.ri import pbe0_fraction
from bloch import FourierGrid, k_partners, reduced_coordinate
from xc import derivatives_lda, gga_response, hse_derivatives, pbe_derivatives
from xc.core import CoreCharge
from xc.fields import LocalXC
from lr.solvers import casida_roots
from lr.parallel import root_call
from lr.periodic_orbitals import PeriodicOrbitals


HYBRIDS = ("hf", "hse", "pbe0")
KERNELS = ("rpa", "lda", "pbe", *HYBRIDS)


@dataclass(frozen=True)
class TDARoots:
    sector: "FiniteQTDA"
    energies_ry: np.ndarray
    x: np.ndarray                 # (hole k, i, a) flattened in C order, then root
    residuals_ry: np.ndarray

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

    def __init__(self, ground, q, *, kernel=None, nocc=None, nvirt=None, libxc=None):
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
                sigma = np.sum(self.grad0**2, axis=-1)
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
                return fft.field(np.sum(self.ig*fft.spectrum(flux), axis=-1))
            v += 4*gga_response(density, grad, self.grad0, self.gga, divergence)
        return v

    def _apply_spin(self, vector):
        g = self.g
        x = np.asarray(vector).ravel()
        dn = np.zeros((2, g.psi.shape[-2]), complex)
        for s, sl, occ, virt, shape in self.spin_blocks:
            block = x[sl].reshape(shape)
            for k, K in enumerate(self.partner):
                left = g.psi[s, k, :, occ].conj() @ block[k]
                dn[s] += self.sqrtw[k]*np.sum(left*g.psi[s, K, :, virt], axis=1)
        fields = self.potential(dn).reshape(dn.shape)
        local = np.empty(x.size, complex)
        for s, sl, occ, virt, shape in self.spin_blocks:
            block = local[sl].reshape(shape)
            for k, K in enumerate(self.partner):
                block[k] = self.sqrtw[k]*project_field(g.psi[s, K, :, virt], fields[s],
                                                      g.psi[s, k, :, occ], g.dv).T
        return self.gaps*x + g.domain.sum(local)

    def apply(self, vector):
        if self.spin_blocks:
            return self._apply_spin(vector)
        g = self.g
        x = np.asarray(vector).reshape(self.gaps.shape)
        density = np.zeros(g.psi.shape[1], complex)
        for k, K in enumerate(self.partner):
            holes = g.psi[k, :, self.occ]
            electrons = g.psi[K, :, self.virt]
            density += self.sqrtw[k]*np.einsum("pa,pa->p", holes.conj() @ x[k], electrons)
        field = self.potential(density.reshape(self.fft.phase.shape))
        local = np.empty_like(self.gaps, dtype=complex)
        for k, K in enumerate(self.partner):
            local[k] = self.sqrtw[k]*project_field(g.psi[K, :, self.virt], field, g.psi[k, :, self.occ], g.dv).T
        if self.exchange is not None:
            local += self.alpha*self.exchange.apply(x, self.partner, self.occ, self.virt)
        return (self.gaps*x + g.domain.sum(local)).ravel()

    def _pair_rows(self, first, stop):
        g = self.g
        pairs = np.empty((stop-first, g.psi.shape[1]), complex)
        for offset, row in enumerate(pairs, first):
            k, i, a = np.unravel_index(offset, self.gaps.shape)
            np.conjugate(g.psi[k, :, self.occ.start+i], out=row)
            row *= g.psi[self.partner[k], :, self.virt.start+a]
            row *= self.sqrtw[k]
        return pairs

    def _local_matrix(self):
        """One response per column. Tile both pair axes to bound the local grid storage."""
        g = self.g
        n = self.gaps.size
        matrix = np.empty((n, n), complex)
        bytes_per_field = np.prod(g.mesh)*np.dtype(complex).itemsize
        batch_size = max(1, (32*1024**2)//bytes_per_field)
        for col in range(0, n, batch_size):
            end_col = min(n, col+batch_size)
            fields = self._pair_rows(col, end_col)
            for field in fields:
                field[:] = self.potential(field.reshape(self.fft.phase.shape)).ravel().conj()
            for row in range(0, n, batch_size):
                end_row = min(n, row+batch_size)
                pairs = self._pair_rows(row, end_row)
                matrix[row:end_row, col:end_col] = (pairs @ fields.T).conj()*g.dv
        matrix = g.domain.sum(matrix)
        matrix.flat[::n+1] += self.gaps.ravel()
        return matrix

    def solve(self, nroots=None, *, tol=1e-10):
        n = self.gaps.size
        count = min(n, 6) if nroots is None else index(nroots)
        if not 1 <= count <= n or not np.isfinite(tol) or tol <= 0:
            raise ValueError("Invalid root count or eigensolver tolerance")
        # One FFT response per pair suffices for a local kernel. Bound both the
        # dense Hamiltonian size and number of field evaluations for automatic selection.
        if self.exchange is None and n <= 1024 and n*np.prod(self.g.mesh) <= 64*1024**2:
            if self.spin_blocks:
                # A column contains only one spin source. The Hartree and mixed
                # XC derivatives contribute to both spin blocks in the result.
                hamiltonian = np.column_stack([self.apply(x) for x in np.eye(n)])
            else:
                hamiltonian = self._local_matrix()
        else:
            hamiltonian = self.apply
        energies, x, residuals = casida_roots(hamiltonian, self.gaps, count, tol, comm=self.g.comm, dtype=complex)
        return TDARoots(self, energies, x, residuals)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", type=Path, help="Scalar ABACUS SCF directory or naolab SCF NPZ")
    cli.add_argument("--q", type=reduced_coordinate, nargs=3, required=True, metavar=("Q1", "Q2", "Q3"))
    cli.add_argument("--kernel", choices=KERNELS)
    cli.add_argument("--nocc", type=int)
    cli.add_argument("--nvirt", type=int)
    cli.add_argument("--nroots", type=int)
    cli.add_argument("--tol", type=float, default=1e-10, help="Eigensolver tolerance in Ry")
    cli.add_argument("--libxc")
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
    sector = FiniteQTDA(g, args.q, kernel=args.kernel, nocc=args.nocc, nvirt=args.nvirt, libxc=args.libxc)
    roots = sector.solve(args.nroots, tol=args.tol)
    def output():
        print(f"q = {sector.q}, {sector.kernel.upper()} singlet TDA, {sector.gaps.size} transitions")
        for i, (e, r) in enumerate(zip(roots.energies_ry, roots.residuals_ry), 1):
            print(f"{i:4d}  {e:.10f} Ry   residual {r:.2e} Ry")
        if args.output:
            save_result(args.output, dict(q=sector.q, k=g.k, k_weights=g.weights, electron_k_indices=sector.partner,
                        kernel=sector.kernel, exx_alpha=sector.alpha,
                        occupied=np.arange(sector.occ.start, sector.occ.stop), virtual=np.arange(sector.virt.start, sector.virt.stop),
                        energies_ry=roots.energies_ry, amplitudes=roots.amplitudes, residuals_ry=roots.residuals_ry))
        if args.stateid:
            groups = [[int(x) for x in value.split(",")] for value in args.groups] if args.groups else None
            report = roots.analyze(groups)
            args.stateid.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
            print(f"Little co-group {report['little_co_group']}, order {report['little_group_order']} ({args.stateid})")
    root_call(g.comm, output)


if __name__ == "__main__":
    main()
