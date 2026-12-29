"""Closed-shell real Gamma TDA with RI exchange and a Libxc HSE06 response."""

import argparse
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator

from abacus_io import (cell_geometry, load_orbitals, read_charge_mesh, read_gamma_wavefunctions,
                       read_input, read_stru, read_upf_header, require_core_free_pseudo)
from ao import density as ao_density, vlocal
from ao.domain import GammaGridDomain
from linalg import hermitian_eigenpairs
from linalg.parallel import configure_device, get_comm, root_call
from ri.integrals import ri_tables
from ri.options import add_low_rank_argument, check_mode, ri_options
from xc import gga_response
from xc.hybrids import HYBRIDS, hybrid
from xc.libxc import scalar_gga
from lr.gamma_force import GammaOrbitals
from lr.gamma_exchange import GammaExchange, transition_field
from lr.solvers import SOLVERS, casida_roots


def load_case(repo, work):
    suffix = read_input(work / "INPUT").get("suffix", "ABACUS")
    out = work / f"OUT.{suffix}"
    inp = read_input(out / "INPUT.info")
    kernel = inp["dft_functional"].lower()
    ks = inp["esolver_type"].lower() == "ksdft"
    ns = int(inp["nspin"])
    if kernel not in ("lda", "pbe", *HYBRIDS) or inp["gamma_only"] != "1" or ns not in (1, 2):
        raise ValueError("Expected real collinear Gamma-point orbitals")
    restricted = ns == 1 and inp.get("lr_unrestricted", "0") == "0"
    if not ks and (inp["xc_kernel"].lower() != kernel or inp["bse_tda"] != "tda"
                   or (restricted and inp["lr_target_spin"] != "singlet")):
        raise ValueError("Expected a matched spin-conserving TDA kernel")
    structure = read_stru(work / "STRU")
    lattice, positions, species = cell_geometry(structure)
    elements = structure["species"]
    auxiliary = tuple(work / el["abfs_file"] for el in elements if "abfs_file" in el)
    upf = [str(work / inp.get("pseudo_dir", ".") / el["pp_file"]) for el in elements]
    for path in upf:
        require_core_free_pseudo(path)
    charges = np.array([float(read_upf_header(path)["z_valence"]) for path in upf])[species]
    orbital_dir = work / inp.get("orbital_dir", (repo / "tests/PP_ORB").resolve())
    orbitals = [str(orbital_dir / el["orb_file"]) for el in elements]
    log = (out / "running_scf.log").read_text()
    if "#SCF IS CONVERGED#" not in log:
        raise ValueError("A converged ground state is required")
    mesh = read_charge_mesh(log)
    if ns == 1:
        c, e, occ = read_gamma_wavefunctions(out / "wf_nao.txt")
    else:
        channels = [read_gamma_wavefunctions(out / f"wfs{s}_nao.txt") for s in (1, 2)]
        c, e, occ = map(np.stack, zip(*channels))
    if ks:
        inp.pop("nocc", None)
        inp.pop("nvirt", None)
    return GammaOrbitals(lattice, positions, species, orbitals, upf, charges, mesh, c, e, occ, inp, auxiliary, out)


class GammaGrid:
    """One real Gamma AO layout and one RI interaction shared by all spin channels."""

    def __init__(self, g, *, device="cpu", comm=None, distributed=False, exchange_device=None,
                 exchange_backend="libri", low_rank_exchange="off", radial=None):
        self.comm = get_comm(comm)
        configure_device(self.comm, device)
        self.out, self.radial = g.out, radial
        self.input = inp = g.fields
        self.device = device
        self.exchange_backend = exchange_backend
        self.low_rank_exchange = check_mode(low_rank_exchange)
        self.exchange_device = device if exchange_device is None else exchange_device
        self.kernel = inp["dft_functional"].lower()
        self.lattice, self.positions, self.species = g.lattice, g.sites, g.species
        self.auxiliary_files = list(g.auxiliary)
        self.orbital_files = g.orbital_files
        basis = self.basis = load_orbitals(g.orbital_files)
        self.nao_per_atom = [len(basis.orbital_indices(it)) for it in g.species]
        self.distributed = distributed
        self.domain = GammaGridDomain(g.mesh, self.comm if distributed else None)
        self.block_size = int(inp["nb2d"]) or 8
        self.grid = self.domain.integrator(self.lattice, self.positions, g.species, basis, device, block_size=self.block_size)
        self.model = hybrid(self.kernel, inp) if self.kernel in HYBRIDS else self.kernel
        self.alpha = self.model.scale if self.kernel in HYBRIDS else 0.
        self.omega = self.model.omega if self.kernel in HYBRIDS else 0.
        self.c_threshold = float(inp.get("exx_c_threshold", 0.))
        self.v_threshold = float(inp.get("exx_v_threshold", 0.))

    def exchange(self, source, *, derivatives=False, symmetry_derivatives=False):
        """Build the exchange operator with the same AO ownership as Gint."""
        if not self.alpha:
            return None
        if self.low_rank_exchange != "all":
            from pylri import RIExchange
        if source not in ("files", "memory"):
            raise ValueError("integrals must be memory or files")
        if derivatives and source == "files":
            raise ValueError("Use in-memory RI integrals to compute exchange forces")
        factors = self.low_rank_exchange == "all" or (
            derivatives and (self.low_rank_exchange == "force" or symmetry_derivatives))
        geometry = self.lattice, self.positions, self.nao_per_atom
        thresholds = dict(c_threshold=self.c_threshold, v_threshold=self.v_threshold,
                          device=self.exchange_device, backend=self.exchange_backend)
        inp = self.input

        def load_geometry():
            if source == "files":
                from pylri import read_ri_blocks
                cs, vs = read_ri_blocks(self.out, len(self.positions))
                return cs, vs, None, None
            options = ri_options(inp, self.kernel, self.auxiliary_files)
            comm = self.comm if self.distributed else None
            tables = ri_tables if self.radial is None else self.radial.ri
            with tables(self.lattice, self.species, self.orbital_files, options, comm) as ri:
                return ri.compute(self.positions, derivatives=derivatives, partition=partition)

        partition = (0, 1)
        if self.distributed:
            thresholds.update(comm=self.comm, process_grid=self.domain.process_grid, block_size=self.block_size)
            if source == 'files':
                if not factors:
                    return RIExchange.from_files(self.out, *geometry, **thresholds)
                cs, vs, dcs, dvs = root_call(self.comm, load_geometry, buffers=True)
                cs = {k: v for k, v in cs.items() if k[0] % self.comm.size == self.comm.rank}
                vs = {k: v for k, v in vs.items() if k[0] % self.comm.size == self.comm.rank}
            else:
                partition = (self.comm.rank, self.comm.size)
                cs, vs, dcs, dvs = load_geometry()
            thresholds['partitioned'] = True
        else:
            cs, vs, dcs, dvs = root_call(self.comm, load_geometry, buffers=True)
        exchange = None if self.low_rank_exchange == "all" else RIExchange(*geometry, cs, vs, **thresholds)
        if factors:
            return GammaExchange(self, cs, vs, dcs, dvs, exchange)
        if derivatives:
            exchange.set_derivatives(dcs, dvs, c_threshold=float(inp["exx_c_grad_threshold"]),
                                     v_threshold=float(inp["exx_v_grad_threshold"]))
        return exchange

    def gradient(self, spectrum):
        return self.domain.irfftn(self.ig*spectrum[..., None])

    def divergence(self, flux):
        return self.domain.irfftn(np.einsum("...i,...i->...", self.ig, self.domain.rfftn(flux)))


class WaterTDA(GammaGrid):
    """One fixed-geometry, closed-shell singlet HF/HSE Gamma response operator."""

    def __init__(self, repo, work, libxc=None, **options):
        self._init(load_case(repo, work), libxc, **options)

    @classmethod
    def from_orbitals(cls, g, libxc=None, **options):
        system = cls.__new__(cls)
        system._init(g, libxc, **options)
        return system

    def _init(self, g, libxc, *, nvirt=None, device="cpu", comm=None, distributed=False,
              exchange_device=None, exchange_backend="libri", low_rank_exchange="off", radial=None):
        super().__init__(g, device=device, comm=comm, distributed=distributed, radial=radial,
                         exchange_device=exchange_device, exchange_backend=exchange_backend,
                         low_rank_exchange=low_rank_exchange)
        inp = g.fields
        c, eps, occupations = g.c, g.e, g.occ
        if c.ndim != 2 or self.kernel == "lda":
            raise ValueError("Use GammaForce for LDA or spin-polarized references")
        nocc = np.count_nonzero(occupations > 1.)
        if nvirt is None:
            nvirt = int(inp.get("nvirt", len(eps)-nocc))
        if not isinstance(nvirt, (int, np.integer)):
            raise ValueError("nvirt must be a positive integer")
        np.testing.assert_allclose(occupations[:nocc], 2., atol=1e-8)
        np.testing.assert_allclose(occupations[nocc:], 0., atol=1e-8)
        if sum(self.nao_per_atom) != c.shape[0] or not 0 < nvirt <= len(eps) - nocc:
            raise ValueError("Wavefunction AO layout or band window mismatch")
        self.occ = c[:, :nocc]
        self.virt = c[:, nocc:nocc+nvirt]
        self.gaps = eps[None, nocc:nocc+nvirt] - eps[:nocc, None]
        self.coulomb, self.ig = self.domain.gamma_kernels(self.lattice, float(inp["ecutrho"]),
                                                          gradient=self.kernel != "hf")
        self.coulomb *= 2  # Closed-shell singlet.
        if self.kernel != "hf":
            row, col = self.domain.ao_axes(self.grid, self.occ)
            rho = ao_density(self.grid, 2*row @ col.T, symmetric=True)
            rho *= occupations.sum() / (self.domain.sum(rho.sum())*self.grid.grid_weight)
            self.grad0 = self.gradient(self.domain.rfftn(rho))
            sigma = np.einsum("...i,...i->...", self.grad0, self.grad0)
            fields, _ = scalar_gga(rho, sigma, self.model, libxc)
            self.vs, self.rr, self.rs, self.ss = fields[1:]

    def local_potential(self, rho):
        rg = self.domain.rfftn(rho)
        potential = self.domain.irfftn(self.coulomb*rg)
        if self.kernel != "hf":
            grad = self.gradient(rg)
            potential += 4*gga_response(rho, grad, self.grad0, (self.vs, self.rr, self.rs, self.ss), self.divergence)
        return potential

    def local_response(self, p):
        pot = self.local_potential(self.domain.density(self.grid, p))
        local = vlocal(self.grid, pot)
        if self.distributed:
            full = np.zeros((self.grid.nao, self.grid.nao))
            full[np.ix_(self.grid.rows, self.grid.cols)] = local
            return self.domain.sum(full)
        return local

    def apply(self, x, exchange):
        amplitude = x.reshape(self.gaps.shape)
        occ = self.occ[self.grid.rows] if self.distributed else self.occ
        virt = self.virt[self.grid.cols] if self.distributed else self.virt
        p = occ @ amplitude @ virt.T
        potential = self.local_potential(ao_density(self.grid, p))
        k = transition_field(exchange, p, self.occ, amplitude, self.virt) if exchange else 0.
        h = vlocal(self.grid, potential) + self.alpha*k
        return (self.gaps*amplitude + self.domain.sum(occ.T @ h @ virt)).ravel()

    def linear_operator(self, exchange):
        """Rank-local operator. solve() distributes its independent trial vectors."""
        n = self.gaps.size
        return LinearOperator((n, n), matvec=lambda x: self.apply(x, exchange), dtype=np.float64)

    def _solve_exchange(self, exchange, nroots, tol, *, solver="iterative"):
        return casida_roots(self.linear_operator(exchange).matvec, self.gaps, nroots, tol,
                            comm=self.comm, independent=not self.distributed, solver=solver)

    def solve(self, nroots=None, *, integrals="memory", tol=1e-12, solver="iterative"):
        """Return energies [Ry], state-first X[root, occupied, virtual], and residual norms [Ry]."""
        if integrals not in ("memory", "files"):
            raise ValueError("integrals must be memory or files")
        if nroots is None:
            nroots = min(2, self.gaps.size)
        roots, vectors, residual = self._solve_exchange(self.exchange(integrals), nroots, tol, solver=solver)
        amplitudes = vectors.T.reshape(nroots, *self.gaps.shape)
        return roots, amplitudes, residual


def lowest_roots(op, nroots, tol):
    return hermitian_eigenpairs(op, nroots, method="eigsh", initial_guess=np.arange(1., op.shape[0]+1), tol=tol)


def verify(system, exchange, atol):
    """Compare the computed TDA matrix and roots with the native reference."""
    from lr.test.water_reference import verify_hybrid_tda
    return verify_hybrid_tda(system, exchange, atol)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--libxc", type=Path)
    parser.add_argument("--integrals", choices=("files", "memory"),
                        help="default is memory for --solve-only, files for validation")
    parser.add_argument("--solve-only", action="store_true", help="solve from ground-state orbitals")
    parser.add_argument("--nroots", type=int, help="number of roots in solve-only mode (default 2)")
    parser.add_argument("--casida-solver", choices=SOLVERS, default="iterative", help="solver in --solve-only mode")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--nvirt", type=int, help="override virtual window (ksdft defaults to all empty bands)")
    parser.add_argument("--atol", type=float, help="absolute matrix and root tolerance in Ry")
    parser.add_argument("--exchange-device", choices=("cpu", "cuda"), help="exchange device (defaults to --device)")
    parser.add_argument("--exchange-backend", choices=("libri", "gdla"), default="libri")
    parser.add_argument("--distributed", action="store_true")
    add_low_rank_argument(parser, forces=False)
    args = parser.parse_args()
    if (args.nroots is not None or args.casida_solver != "iterative") and not args.solve_only:
        parser.error("--nroots and --casida-solver require --solve-only")
    if args.atol is not None and args.solve_only:
        parser.error("--atol controls comparison with a native reference")
    system = WaterTDA(args.repo, args.work, args.libxc, nvirt=args.nvirt, device=args.device, distributed=args.distributed,
                      exchange_device=args.exchange_device, exchange_backend=args.exchange_backend,
                      low_rank_exchange=args.low_rank_exchange)
    source = args.integrals or ("memory" if args.solve_only else "files")
    if args.solve_only:
        roots, _, residual = system.solve(args.nroots, integrals=source, solver=args.casida_solver)
        if system.comm.rank == 0:
            print(f"{system.kernel.upper()} singlet TDA at Gamma, {system.gaps.size} transitions")
            print("Root    excitation [Ry]    residual [Ry]")
            for index, (energy, error) in enumerate(zip(roots, residual), 1):
                print(f"{index:4}    {energy:.12f}    {error:.3e}")
        raise SystemExit(0)
    # The stock Cs/Vs writer uses six significant digits. These thresholds are
    # based on comparison with a 17-digit export of the same native integrals.
    tolerance = 2e-8
    if source == "files":
        tolerance = 2e-5 if system.kernel == "hf" else 2e-6
    verify(system, system.exchange(source), tolerance if args.atol is None else args.atol)
