"""Compare real Γ exchange, forces and stress from the same closed-shell HSE KS run."""
import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from mpi4py import MPI
from pyabacus.ModuleRI import generate_ri_integrals
from pylri import RIExchange, gdla_compiled
from abacus_io import read_gamma_wavefunctions
from linalg.parallel import root_call
from lr.test.check_ri_integrals import reference_case


def inputs(work):
    lat, sites, species, files, aux, out, info = reference_case(work, None)
    if (info['dft_functional'].lower(), info['nspin'], info['gamma_only']) != ('hse', '1', '1'):
        raise ValueError("Expected real closed-shell Gamma HSE input")
    settings = dict(kernel="hse", auxiliary_files=aux, omega=float(info["exx_erfc_omega"]),
                    lcao_ecut=float(info["lcao_ecut"]), lcao_dk=float(info["lcao_dk"]),
                    lcao_dr=float(info["lcao_dr"]), lcao_rmax=float(info["lcao_rmax"]),
                    rmesh_times=float(info["exx_ccp_rmesh_times"]),
                    pca_threshold=float(info["exx_pca_threshold"]),
                    cs_inv_thr=float(info["exx_cs_inv_thr"]),
                    singularity_correction=info["exx_singularity_correction"])

    def fit(lattice, positions, derivatives):
        return generate_ri_integrals(lattice, positions, species, files, derivatives=derivatives, **settings)

    c, v, dc, dv = fit(lat, sites, True)
    counts = [c[i, i, (0, 0, 0)].shape[1] for i in range(len(species))]
    coeff, _, occ = read_gamma_wavefunctions(out / "wf_nao.txt")
    nocc = np.count_nonzero(occ > 1.)
    if not 0 < nocc < len(occ):
        raise ValueError("Need occupied and empty KS orbitals")
    gs = (coeff * (occ/2)) @ coeff.T
    trial = np.outer(coeff[:, nocc-1], coeff[:, nocc])
    return (lat, sites, counts, c, v), (dc, dv), gs, trial, fit


def stress_fd(data, step):
    # Hold the single-spin AO density fixed and strain the lattice and sites.
    (lat, sites, counts, _, _), _, gs, _, fit = data

    def energy(a, b, delta):
        deformation = np.eye(3)
        deformation[a, b] += delta
        cell, pos = lat @ deformation.T, sites @ deformation.T
        c, v, _, _ = fit(cell, pos, False)
        h = RIExchange(cell, pos, counts, c, v).apply_exchange(gs)
        return .5 * np.sum(gs * h)

    stress = np.zeros((3, 3))
    for a, b in np.ndindex(3, 3):
        stress[a, b] = (energy(a, b, -step) - energy(a, b, step)) / (2*step*abs(np.linalg.det(lat)))
    return stress


def benchmark(work, device, repeat, fd_step):
    comm = MPI.COMM_WORLD
    if not gdla_compiled:
        raise RuntimeError("Rebuild pylri with PYLRI_GDLA=ON")
    if comm.rank == 0:
        print(f"{device} ranks={comm.size} OMP_NUM_THREADS={os.getenv('OMP_NUM_THREADS')} repeats={repeat}")
    # Only the input owner fits the tensors. Propagate errors before collectives.
    data = None

    def prepare():
        nonlocal data
        data = inputs(work)
        args, deriv, gs, trial, _ = data
        print(f"{len(args[2])} atoms, {sum(args[2])} AOs, {len(args[3])} C and {len(args[4])} V blocks")
        ref = RIExchange(*args)
        ref.set_derivatives(*deriv)
        ref.set_stress_derivatives(*deriv)
        return {key: call() for key, call in operations(ref, gs, trial).items()}

    def operations(exx, gs, trial):
        return {"matrix": lambda: exx.apply_exchange(trial),
                "force_same": lambda: exx.exchange_force(trial, trial),
                "force_mixed": lambda: exx.exchange_force(trial, gs),
                "stress": lambda: exx.exchange_stress(gs)}

    reference = root_call(comm, prepare)
    args, deriv, gs, trial, _ = data if data is not None else ((None,)*5, (None, None), None, None, None)

    def timed(call):
        comm.Barrier()
        t0 = perf_counter()
        result = call()
        elapsed = perf_counter() - t0
        return result, comm.allreduce(elapsed * 1000., op=MPI.MAX)

    runs = {}
    for backend in ("libri", "gdla"):
        exx, setup = timed(lambda: RIExchange(*args, backend=backend, device=device, comm=comm))
        _, force_setup = timed(lambda: exx.set_derivatives(*deriv))
        _, stress_setup = timed(lambda: exx.set_stress_derivatives(*deriv))
        runs[backend] = operations(exx, gs, trial)
        if comm.rank == 0:
            print(f"{backend} setup ms: geometry={setup:.4f} force={force_setup:.4f} stress={stress_setup:.4f}")
    gdla_stress = None
    for key, ref in reference.items():
        samples = {name: [] for name in runs}
        errors = {name: 0. for name in runs}
        for k in range(-2, repeat):
            for name in (reversed(runs) if k % 2 else runs):
                value, elapsed = timed(runs[name][key])
                if key == "stress" and name == "gdla":
                    gdla_stress = value
                local = float(np.max(abs(value-ref)))
                error = comm.allreduce(local if np.isfinite(local) else np.inf, op=MPI.MAX)
                errors[name] = max(errors[name], error)
                if error > 1e-10 * max(1., np.max(abs(ref))):
                    raise AssertionError(f"{name} {key} error {error} against CPU LibRI")
                if k >= 0:
                    samples[name].append(elapsed)
        if comm.rank == 0:
            ri, gd = (np.median(samples[name]) for name in ("libri", "gdla"))
            print(f"{key:12} ms libri={ri:.6f} gdla={gd:.6f} speedup={ri/gd:.3f} "
                  f"max_error={max(errors.values()):.3e}", flush=True)
    if fd_step:
        fd = root_call(comm, lambda: stress_fd(data, fd_step))
        if comm.rank == 0:
            print("LibGDLA single-spin EXX stress (Ry/Bohr^3)", gdla_stress)
            print("finite difference", fd, "max_error", np.max(abs(fd-gdla_stress)))
        np.testing.assert_allclose(gdla_stress, fd, atol=2e-9, rtol=2e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="KS directory containing INPUT, STRU and OUT.*/wf_nao.txt")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--fd-step", type=float, default=0., help="positive strain step for 18 additional RI fits")
    args = parser.parse_args()
    if args.repeat < 1 or args.fd_step < 0 or not np.isfinite(args.fd_step):
        parser.error("provide a positive repeat count and a finite nonnegative strain step")
    benchmark(args.work.resolve(), args.device, args.repeat, args.fd_step)
