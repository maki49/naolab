"""Compare native full and reduced HSE contractions on one frozen Si PBE density."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from mpi4py import MPI
from pylri import PeriodicRIExchange, gdla_compiled

from abacus_io import load_orbitals
from ao import fold_blocks
from periodic.domain import GridDomain
from periodic.mesh import product_mesh
from ri.integrals import atom_rows, density_blocks, fit_periodic
from dft import run_scf
from dft.src.exchange_stars import ExchangeStars
from dft.src.inputs import System
from dft.src.symmetry import Symmetry
from dft.test.verify_scf import ROOT, prepare


def sample(comm, size, basis_name, libxc=None):
    """One spin of the converged Si density, with common local C,V and no screening."""
    with TemporaryDirectory() as tmp:
        case = Path(tmp)/"si"
        prepare(case, "si")
        (case/"KPT").write_text(f"K_POINTS\n0\nGamma\n{size} {size} {size} 0 0 0\n")
        path = case/"INPUT"
        text = path.read_text().replace("smearing_method fixed", "smearing_method fd\nsmearing_sigma 0.005")
        if basis_name == "dzp":
            stru = case/"STRU"
            orbs = ROOT/"pyabacus-int/tests/PP_ORB"
            stru.write_text(stru.read_text().replace("Si_dojo_6au_sz.orb", "Si_gga_6au_100Ry_2s2p1d.orb"))
            text = text.replace(f"orbital_dir {ROOT/'tests/PP_ORB'}", f"orbital_dir {orbs}")
            text = text.replace("nbands 8", "nbands 26")
        path.write_text(text)
        state = run_scf(case, comm=comm, symmetry=1, libxc=libxc, forces=False)
        if not state["converged"]:
            raise RuntimeError("Si PBE preparation did not converge")
        path.write_text(path.read_text().replace("dft_functional pbe", "dft_functional hse"))
        g = System(case)
    domain = GridDomain(g.mesh, comm if comm.size > 1 else None)
    basis = load_orbitals(g.orbitals)
    sym = Symmetry(g, basis, domain, 1)
    offsets = np.cumsum([0]+[len(basis.orbital_indices(it)) for it in g.species])
    period, _ = product_mesh(g.k, g.weights)
    stars = ExchangeStars(sym, period, comm, 1)
    rows = atom_rows(len(g.sites), comm)
    c, f = (state[key][sym.reps] for key in ("coefficients", "occupations"))
    p = (c*(f[:, None, :]/2)) @ c.conj().swapaxes(-1, -2)
    full = sym.matrices([p])[0]
    dm = {key: x.real for key, x in density_blocks(full, g.k, period, offsets, rows)}
    cs, vs, _, _ = fit_periodic(g.lattice, g.sites, g.species, g.orbitals, period, g.ri, comm)
    return (g.lattice, g.sites, np.diff(offsets), cs, vs, period), stars, domain, sym, p, dm, offsets


def benchmark(comm, size, device, repeats, libxc, basis_name):
    args, stars, domain, sym, p, dm, offsets = sample(comm, size, basis_name, libxc)
    lattice, *_, period = args
    k = sym.k[sym.reps]
    if not comm.rank:
        print(f"Si {basis_name} HSE on PBE D, {size}^3, {len(k)} representatives, "
              f"{len(stars.sectors)}/{stars.count} blocks, {comm.size} ranks, {device}", flush=True)
    engines = {}
    for backend in (["libri", "gdla"] if gdla_compiled else ["libri"]):
        for reduced in (False, True):
            engines[backend, reduced] = PeriodicRIExchange(
                *args, backend=backend, comm=comm, device=device, partitioned=True,
                sectors=stars.sectors if reduced else None)
    times = {key: [] for key in engines}
    errors = {key: np.zeros(3) for key in engines}
    reference = None
    # Rotate the order and discard two warmup rounds. Timed calls include
    # Python/native conversion and the return to the owning row on the host.
    for r in range(repeats+2):
        keys = list(engines)
        start = r % len(keys)
        for key in keys[start:]+keys[:start]:
            comm.Barrier()
            t0 = perf_counter()
            blocks = engines[key].apply_exchange(dm)
            t1 = perf_counter()
            if key[1]:
                blocks, = stars.restore([blocks])
            t2 = perf_counter()
            matrix = domain.sum(fold_blocks(blocks, lattice, k, offsets))
            t3 = perf_counter()
            elapsed = np.array([t1-t0, t2-t1, t3-t0])*1.e3
            comm.Allreduce(MPI.IN_PLACE, elapsed, op=MPI.MAX)
            if r >= 2:
                times[key].append(elapsed)
            cells = {(i, j, tuple(np.remainder(a, period))): b for (i, j, a), b in blocks.items()}
            # Spin degeneracy two cancels the 1/2 in the energy.
            energy = .25*np.einsum("k,kij,kji->", sym.star_weights, p, matrix).real
            if reference is None:
                reference, ref_k, ref_e = cells, matrix, energy
            dr = max((np.max(abs(cells.get(a, 0.)-reference.get(a, 0.)))
                      for a in cells.keys() | reference.keys()), default=0.)
            delta = np.array([dr, abs(matrix-ref_k).max(), abs(energy-ref_e)])
            comm.Allreduce(MPI.IN_PLACE, delta, op=MPI.MAX)
            errors[key] = np.maximum(errors[key], delta)
            if not np.all(delta < 1.e-8):
                raise AssertionError(f"{key}: inconsistent K(R), K(k), energy: {delta}")
    if not comm.rank:
        print(f"EXX {ref_e:.12f} Ry, median of {repeats} steps in ms")
        print("backend mode    apply   restore   through_K(k)   max_dK(R)    max_dK(k)    max_dE")
        for key, values in times.items():
            mode = "stars" if key[1] else "full"
            print(f"{key[0]:6} {mode:5}", *(f"{v:8.3f}" for v in np.median(values, axis=0)),
                  "   ", *(f"{v:11.3e}" for v in errors[key]), flush=True)
    return times, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=3)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--basis", choices=("sz", "dzp"), default="sz")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--libxc")
    args = parser.parse_args()
    if min(args.size, args.repeats) < 1:
        parser.error("size and repeats must be positive")
    benchmark(MPI.COMM_WORLD, args.size, args.device, args.repeats, args.libxc, args.basis)
