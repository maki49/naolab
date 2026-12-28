"""Compute phonons and screened electron–phonon vertices on a list of wave vectors."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import physical_constants

from abacus_io import save_result
from linalg.parallel import get_comm, root_call
from periodic.bloch import FourierGrid
from periodic.mesh import k_partners, reduced_coordinate
from ri.options import add_low_rank_argument
from symbasis.options import add_integral_arguments
from .ground import GroundState
from .phonons import ForceResponse, force_repeat, phonon_modes, project_vertices
from .response import WaveVector
from .symmetry import restore, restore_fields, stars


def _solve(ground, q, star, tol, force_step, max_cells, options, save_fields):
    wave = WaveVector(ground, q, little_group=star.little, **options)
    force = ForceResponse(wave, max_cells)
    columns, vertices, pulay, dmus, residuals = [], [], [], [], []
    fields = []
    directions = [divmod(int(j), 3) for j in star.seeds]
    for (atom, axis), response in zip(directions, wave.solve_many(directions, tol)):
        columns.append(force.column(atom, axis, response, force_step))
        vertices.append(response.D)
        pulay.append(response.D_pulay)
        if save_fields:
            fields.append(response.field)
        dmus.append(np.real_if_close(response.dmu))
        residuals.append((response.iterations, response.sternheimer_residual, response.dm_residual,
                          response.density_residual))
    if wave.symmetry_derivatives and ground.alpha and wave.exchange.operations:
        wave.symmetry_info["derivative_k_pairs"] = np.array([wave.exchange.pair_counts[d] for d in directions])
    return (np.stack(columns, axis=1), np.asarray(vertices), np.asarray(pulay),
            np.asarray(dmus, complex), np.asarray(residuals), wave.symmetry_info, np.asarray(fields))


def calculate(ground, q, **options):
    """Single-q interface. With symmetry, use its little group for directions."""
    return next(calculate_many(ground, [q], **options))


def calculate_many(ground, points, *, tol=1e-9, force_step=1e-3, max_cells=64, frequency_floor=1e-6,
                   gamma_asr=True, symmetry=False, real_gmres=True, symmetry_basis=False,
                   symmetry_grid="ao", symmetry_exchange="ao", symmetry_memory_mib=1024, low_rank_exchange=None,
                   symmetry_derivatives=False, save_fields=False, comm=None):
    """Collectively yield complete results in input order on every rank.

    The default communicator is MPI.COMM_WORLD when mpi4py is available.
    Use MPI.COMM_SELF for independent, rank-local calls.
    save_fields includes local screened perturbations for Pulay post-correction.
    """
    comm = get_comm(comm)
    if save_fields and ground.nspin != 1:
        raise ValueError("Saving scalar Pulay fields requires nspin=1")
    symmetry = symmetry or symmetry_basis or symmetry_derivatives or symmetry_grid != "ao" or symmetry_exchange != "ao"
    options = dict(real_gmres=real_gmres, symmetry_basis=symmetry_basis, symmetry_grid=symmetry_grid,
                   symmetry_exchange=symmetry_exchange, symmetry_memory_mib=symmetry_memory_mib,
                   low_rank_exchange=low_rank_exchange, symmetry_derivatives=symmetry_derivatives)
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Supply a nonempty list of finite q triplets")
    points = points-np.floor(points+.5)
    partners = [k_partners(ground.k, ground.weights, q) for q in points]
    repeats = [force_repeat(q, max_cells) for q in points]
    plan = stars(ground, points, repeats, symmetry)
    # stars() orders representatives by their first requested image, which
    # need not be the representative itself. Keep seeds only on their owner.
    by_index = {i: (n % comm.size, star) for n, star in enumerate(plan) for i in star.images}
    saved = {}

    def assemble(i, star):
        j, q = star.source, points[i]
        columns, vertices, pulay, dmus, diagnostics, info, fields = saved[j]
        iterations = np.zeros(3*len(ground.sites), int)
        if i == j:
            iterations[star.seeds] = diagnostics[:, 0]
        if symmetry:
            if i != j:
                FourierGrid(ground.mesh, ground.lattice, ground.cutoff, q)
            phi, vertices, errors, pulay, dmus = restore(
                ground, points[j], partners[j], star.seeds, star.images[i],
                columns, vertices, diagnostics, pulay_vertices=pulay, dmu_seeds=dmus)
        else:
            phi, errors = columns, diagnostics[:, 1:]
        result = _assemble(ground, q, partners[i], phi, vertices, pulay, dmus, iterations, errors,
                           points[j], star.seeds, repeats[j], tol, force_step, frequency_floor, gamma_asr)
        result.update(info)
        if save_fields:
            if symmetry:
                fields = restore_fields(ground.mesh, points[j], star.seeds, star.images[i], fields)
            result["field_Ry_per_bohr"] = fields.reshape(len(ground.sites), 3, -1)
        return result

    for start in range(0, len(plan), comm.size):
        batch = plan[start:start+comm.size]
        error = None
        if comm.rank < len(batch):
            star = batch[comm.rank]
            j = star.source
            try:
                saved[j] = _solve(ground, points[j], star, tol, force_step, max_cells, options, save_fields)
            except Exception as exc:
                if comm.size == 1:
                    raise
                error = f"q[{j}] on rank {comm.rank}: {type(exc).__name__}: {exc}"
        if comm.size > 1:
            for message in comm.allgather(error):
                if message:
                    raise RuntimeError(message)

        stop = start + len(batch)
        end = min(plan[stop].images) if stop < len(plan) else len(points)
        for i in range(min(batch[0].images), end):
            owner, star = by_index[i]
            result = root_call(comm, lambda: assemble(i, star), root=owner, buffers=True)
            if owner == comm.rank and i == max(star.images):
                del saved[star.source]
            yield result
            del result


def _assemble(ground, q, partner, phi, vertices, pulay, dmus, iterations, errors, source, seeds, repeat,
              tol, force_step, frequency_floor, gamma_asr):
    nat = len(ground.sites)
    asr = gamma_asr and np.max(abs(q)) < 1e-12
    herm_error = np.max(abs(phi-phi.conj().T))
    if not np.isfinite(herm_error) or herm_error > 1e-4:
        raise ValueError(f"Raw Hessian is not Hermitian: {herm_error:.4g} Ry/Bohr²")
    phi_used = (phi+phi.conj().T)/2
    if asr:
        translation = np.tile(np.eye(3), (nat, 1))
        projector = np.eye(3*nat) - translation @ translation.T/nat
        phi_used = projector @ phi_used @ projector
    dyn, omega2, omega, modes, valid, coupling = phonon_modes(phi_used, ground.masses, vertices, frequency_floor)
    coupling_pulay = project_vertices(ground.masses, pulay, omega, modes, valid)
    dmu_cart = np.real_if_close(dmus)
    inv = np.repeat(ground.masses, 3) * (
        physical_constants["atomic mass constant"][0] / physical_constants["electron mass"][0])
    inv = 1. / np.sqrt(inv)
    dmu_mode = np.full((len(omega), *dmu_cart.shape[1:]), np.nan + 0j)
    if np.any(valid):
        disp = (modes[:, valid] * inv[:, None]) / np.sqrt(2 * omega[valid])
        dmu_mode[valid] = np.tensordot(disp.T, dmu_cart, axes=1)
    dmu_mode = np.real_if_close(dmu_mode)
    time = physical_constants["atomic unit of time"][0]
    fermi = getattr(ground, "fermi", None)
    return dict(q=q, k=ground.k, k_plus_q=partner, k_weights=ground.weights,
                phase_convention="Bloch and displacement phases exp(+2pi i k.R), exp(+2pi i q.R); no ionic basis phase",
                lattice_bohr=ground.lattice, positions_bohr=ground.sites, masses_u=ground.masses,
                atomic_symbols=ground.symbols, fft_mesh=ground.mesh, ecutrho_Ry=ground.cutoff, response_tol=tol,
                band_energy_Ry=ground.e, occupations=ground.occ, nocc=ground.no, nspin=ground.nspin,
                metallic=bool(getattr(ground, "metallic", False)),
                smearing_method=getattr(ground, "smearing", "fixed"),
                smearing_sigma_Ry=float(getattr(ground, "width", 0.)),
                fermi_Ry=np.asarray(fermi, float) if fermi is not None else np.nan,
                nelec=float(ground.ne), nupdown=float(getattr(ground, "nupdown", 0.)),
                functional=ground.functional, exx_alpha=ground.alpha,
                D_Ry_per_bohr=vertices.reshape(nat, 3, *vertices.shape[1:]),
                D_pulay_Ry_per_bohr=pulay.reshape(nat, 3, *pulay.shape[1:]),
                dmu_Ry_per_bohr=dmu_cart.reshape(nat, 3, *dmu_cart.shape[1:]),
                phi_raw_Ry_per_bohr2=phi, phi_used_Ry_per_bohr2=phi_used,
                dynamical_au=dyn, omega2_au=omega2, signed_frequency_THz=omega/(2*np.pi*time*1e12),
                eigenvectors=modes, valid_mode=valid, g_Ry=coupling, g_pulay_Ry=coupling_pulay,
                dmu_mode_Ry=dmu_mode,
                gamma_asr_applied=asr, hermiticity_error=herm_error, force_step_bohr=force_step,
                force_supercell=repeat, frequency_floor_au=frequency_floor,
                representative_q=source, representative_directions=seeds, iterations=iterations,
                sternheimer_residual=errors[:, 0], dm_residual=errors[:, 1], density_residual=errors[:, 2],
                ground_metric_error=ground.metric_error, ground_ks_residual_Ry=ground.ks_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="Full-band naolab SCF NPZ or scalar ABACUS output directory")
    momenta = parser.add_mutually_exclusive_group(required=True)
    momenta.add_argument("--q", type=reduced_coordinate, nargs=3, metavar=("Q1", "Q2", "Q3"))
    momenta.add_argument("--q-file", type=Path, help="JSON list of q triplets, in desired output order")
    parser.add_argument("--output", type=Path, required=True, help="NPZ for --q or directory for --q-file")
    parser.add_argument("--symmetry", action="store_true", help="Reduce scalar DFPT by crystal symmetry")
    parser.add_argument("--save-fields", action="store_true",
                        help="Save local screened fields for second-order Pulay correction")
    parser.add_argument("--symmetry-basis", action="store_true",
                        help="Solve scalar screening in displacement irreps of the q little group")
    parser.add_argument("--symmetry-derivatives", action="store_true",
                        help="Reduce scalar grid and RI source derivatives and displaced forces")
    add_integral_arguments(parser)
    add_low_rank_argument(parser)
    parser.add_argument("--complex-gmres", action="store_true", help="Force complex screening at self-inverse q")
    parser.add_argument("--libxc", help="Path to a Libxc shared library")
    parser.add_argument("--tol", type=float, default=1e-9)
    parser.add_argument("--force-step", type=float, default=1e-3, help="Tangent differentiation step in Bohr")
    parser.add_argument("--max-cells", type=int, default=64, help="Largest diagonal supercell for force evaluation")
    parser.add_argument("--frequency-floor", type=float, default=1e-6, help="Minimum positive angular frequency in a.u. for g")
    parser.add_argument("--no-gamma-asr", action="store_true", help="Keep the raw translation drift at Gamma")
    args = parser.parse_args()
    if args.case.is_file():
        with np.load(args.case, allow_pickle=False) as state:
            ground = GroundState.from_scf(state, args.libxc, low_rank_exchange=args.low_rank_exchange)
    else:
        ground = GroundState(args.case, args.libxc, low_rank_exchange=args.low_rank_exchange)
    comm = get_comm()
    points = [args.q]
    if args.q_file:
        points = json.loads(args.q_file.read_text())
        root_call(comm, lambda: args.output.mkdir(parents=True, exist_ok=True))
    results = calculate_many(ground, points, tol=args.tol, force_step=args.force_step, max_cells=args.max_cells,
                             frequency_floor=args.frequency_floor, gamma_asr=not args.no_gamma_asr,
                             symmetry=args.symmetry, symmetry_basis=args.symmetry_basis,
                             symmetry_grid=args.symmetry_grid, symmetry_exchange=args.symmetry_exchange,
                             symmetry_memory_mib=args.symmetry_memory_mib, symmetry_derivatives=args.symmetry_derivatives,
                             real_gmres=not args.complex_gmres, save_fields=args.save_fields, comm=comm)
    for i, result in enumerate(results):
        path = args.output/f"q{i}.npz" if args.q_file else args.output
        root_call(comm, lambda: save_result(path, result))
        if comm.rank:
            continue
        print(f"q = {result['q']}; signed frequencies (THz) = {result['signed_frequency_THz']}")
        print(f"max density residual = {max(result['density_residual']):.3e}, "
              f"raw force-constant Hermiticity error = {result['hermiticity_error']:.3e} Ry/Bohr²")
        print(f"Wrote {path} with {sum(result['valid_mode'])} normalized modes")


if __name__ == "__main__":
    main()
