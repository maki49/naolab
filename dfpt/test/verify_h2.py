"""Check one finite-q H2 DFPT calculation against twelve independent native displaced SCFs."""
import argparse
from pathlib import Path
import shutil
import subprocess

import numpy as np

from abacus_io import (native_tables, read_complex_matrix, read_cube, read_gamma_wavefunctions,
                       read_input, read_k_wavefunctions, read_stru, save_result)
from ao.test.sampled import project_field, sample_bloch
from periodic.images import translations
from dfpt.ground import GroundState
from dfpt.response import WaveVector
from dfpt.run import calculate


H2_EXAMPLE = Path(__file__).resolve().parents[1] / "examples/h2"


def scf(path, abacus, inputs):
    path.mkdir(parents=True, exist_ok=False)
    for filename, content in inputs.items():
        (path/filename).write_text(content)
    with (path/"scf.stdout").open("w") as log:
        subprocess.run([abacus], cwd=path, stdout=log, stderr=subprocess.STDOUT, check=True)
    out = path / "OUT.h2"
    if not (out/"running_scf.log").exists() or "#SCF IS CONVERGED#" not in (out/"running_scf.log").read_text():
        raise RuntimeError(f"Unconverged native SCF; see {path}/scf.stdout")
    return out


def generate(work, executable, pp_orb, step, ddh=False):
    sample = H2_EXAMPLE
    inp = (sample/"INPUT").read_text() + f"pseudo_dir {pp_orb}\norbital_dir {pp_orb}\n"
    if ddh:
        inp = inp.replace("dft_functional lda", "dft_functional pbe0")
        options = read_input(sample.parent/"h2-ddh"/"INPUT")
        inp += "".join(f"{k} {v}\n" for k, v in options.items() if k.startswith("exx_"))
        inp += "out_ndigits 16\n"
    structure = (sample/"STRU").read_text()
    if ddh:
        # Translate by half an FFT spacing. At the exact bond midpoint a
        # finite step would cross the ground-state PBE |grad rho|^2 cutoff.
        for x in ("3.239579014303", "4.760420985697"):
            structure = structure.replace(x, f"{float(x)+8/(2*36):.12f}")
    kpt = "K_POINTS\n0\nGamma\n3 1 1 0 0 0\n" if ddh else (sample/"KPT").read_text()
    scf(work/"primitive", executable, dict(INPUT=inp, STRU=structure, KPT=kpt))
    fields = read_input(work/"primitive"/"INPUT")
    for key, value in dict(nx=108, nbands=6, out_pot="1 12", out_chg="1 12").items():
        fields[key] = value
    if ddh:
        fields.update(gamma_only=1, out_mat_exxk="1 16")
    input_sc = "INPUT_PARAMETERS\n" + "".join(f"{key} {val}\n" for key, val in fields.items())
    head, xyz = structure.rsplit("\n2\n", 1)
    head = head.replace("8 0 0\n", "24 0 0\n") + "\n6\n"
    positions = np.array([list(map(float, line.split()[:3])) for line in xyz.splitlines()])
    super_kpt = "K_POINTS\n0\nGamma\n1 1 1 0 0 0\n" if ddh else "K_POINTS\n1\nDirect\n0 0 0 1\n"
    for atom in range(2):
        for axis in range(3):
            for sign in (-1, 1):
                sites = np.tile(positions, (3, 1))
                for cell in range(3):
                    sites[2*cell:2*cell+2, 0] += cell*8
                    sites[2*cell+atom, axis] += sign*step*np.cos(2*np.pi*cell/3)
                rows = "".join(" ".join(f"{x:.14f}" for x in row)+" 1 1 1\n" for row in sites)
                scf(work/f"H{atom}{'xyz'[axis]}_{sign:+d}", executable,
                    dict(INPUT=input_sc, STRU=head+rows, KPT=super_kpt))


def fixed_kb(g, lattice, ao_sites, beta_sites):
    """Equilibrium bra and ket AOs, displaced KB projectors, supercell Gamma; value-only integrals."""
    result = np.zeros((len(ao_sites), len(ao_sites)))
    for center in beta_sites:
        info = g.tables.info[0]
        b = np.zeros((len(ao_sites), len(info.snap_channels)))
        for i, site in enumerate(ao_sites):
            reach = g.basis.rcut_max() + g.tables.beta.rcut_max()
            for _, r in translations(lattice, center-site, reach):
                value, = g.tables.b.snap(0, 0, 0, 0, 0, r, False)
                b[i] += value
        result += b @ info.coupling @ b.T
    return result


def fixed_exchange(g, lattice, equilibrium, moved, out):
    """Project the native displaced Gamma exchange matrix onto equilibrium H 1s orbitals."""
    def overlap(bra):
        s = np.zeros((6, 6))
        orbitals = g.tables.orbitals[0]
        for i, a in enumerate(bra):
            for j, b in enumerate(moved):
                r = [r for _, r in translations(lattice, b-a, 2*g.basis.rcut_max())]
                if r:
                    s[i, j] = g.tables.s.calculate_batch(orbitals, orbitals, np.array(r), cal_grad=False)[0].sum()
        return s
    change = np.linalg.solve(overlap(moved), overlap(equilibrium).T)
    fock = read_complex_matrix(out/"vexxk_nao.txt", (6, 6))
    return change.T @ fock @ change


def reference(work, g, wave, atom, axis, step, chi):
    cells = np.arange(3)
    qphase = np.exp(2j*np.pi*cells/3)
    ao_sites = (g.sites + np.outer(cells, g.lattice[0])[:, None, :]).reshape(6, 3)
    sc_lattice = g.lattice.copy()
    sc_lattice[0] *= 3
    data = []
    for sign in (-1, 1):
        out = work/f"H{atom}{'xyz'[axis]}_{sign:+d}"/"OUT.h2"
        f = native_tables((out/"running_scf.log").read_text(), "TOTAL-FORCE (eV/Angstrom)", 6)[-1]
        field = read_cube(out/"pot.cube")
        density = read_cube(out/"chg.cube")
        beta_sites = ao_sites.copy()
        beta_sites[atom::2, axis] += sign*step*qphase.real
        kb = fixed_kb(g, sc_lattice, ao_sites, beta_sites)
        if g.alpha:
            c, e, occ = read_gamma_wavefunctions(out/"wf_nao.txt")
            kb = kb + fixed_exchange(g, sc_lattice, ao_sites, beta_sites, out)
        else:
            c, e, occ = read_k_wavefunctions(out/"wfk1_nao.txt")
        data.append((f*0.5291770/13.605698, field, density, (c*occ) @ c.conj().T,
                     (c*(e*occ)) @ c.conj().T, kb))
    df, dv, drho, dp, dw, dk = [(p-m)/(2*step) for m, p in zip(*data)]
    phi = -2/3 * qphase.conj() @ df.reshape(3, 6)
    field = 2/3 * qphase.conj() @ dv.reshape(3, -1)
    density = 2/3 * qphase.conj() @ drho.reshape(3, -1)
    fourier = [np.kron(np.exp(2j*np.pi*cells*k[0])[:, None], np.eye(2))/np.sqrt(3) for k in g.k]
    def unfold(matrix):
        return np.array([2*fourier[K].conj().T @ matrix @ fourier[k] for k, K in enumerate(wave.partner)])
    bare = unfold(dk)
    for k, K in enumerate(wave.partner):
        bare[k] += project_field(chi[K], field, chi[k], g.dv)
    D = g.c[wave.partner].conj().transpose(0, 2, 1) @ bare @ g.c
    return phi, D, field, density, unfold(dp), unfold(dw)


def check(work, step, libxc, ddh=False):
    g = GroundState(work/"primitive", libxc)
    if ddh and (g.functional != "pbe0" or g.alpha != .32):
        raise ValueError("--ddh requires the PBE0 reference with exx_fock_alpha=0.32")
    q = np.array([1/3, 0., 0.])
    xyz = read_stru(work/"H0x_+1"/"STRU")["species"][0]["atom"][0]["coord"]
    if abs(xyz[0] - g.sites[0, 0] - step) > 1e-10:
        raise ValueError("--step differs from the displacement in the reference STRU")
    result = calculate(g, q, force_step=step)
    wave, reverse = WaveVector(g, q), WaveVector(g, -q)
    errors = {}
    def compare(key, a, b):
        errors[key] = max(errors.get(key, 0.), np.max(abs(a-b)))
    chi = sample_bloch(g.grid.integrator, g.k, g.grid.npoints)[0]
    phi_fd = []
    vertices_fd = []
    for atom in range(2):
        for axis in range(3):
            response = wave.solve(atom, axis)
            minus = reverse.solve(atom, axis)
            reference_phi, D, field, density, dp, dw = reference(work, g, wave, atom, axis, step, chi)
            phi_fd.append(reference_phi)
            vertices_fd.append(D)
            compare("field_Ry/Bohr", response.field, field)
            compare("density", response.density, density)
            compare("P", response.dp, dp)
            compare("W", response.dw, dw)
            compare("D_Ry/Bohr", result["D_Ry_per_bohr"][atom, axis], D)
            compare("Phi_Ry/Bohr2", result["phi_raw_Ry_per_bohr2"][:, 3*atom+axis], reference_phi)
            compare("adjoint_D", response.D[reverse.partner], minus.D.conj().transpose(0, 2, 1))
    # Independently use eV/Angstrom force differences and SI constants for the phonon normalization.
    from scipy.constants import atomic_mass, physical_constants, hbar
    bohr = physical_constants["Bohr radius"][0]
    ry = physical_constants["Rydberg constant times hc in J"][0]
    mass = np.repeat(g.masses, 3)*atomic_mass
    phi = np.stack(phi_fd, axis=1)
    dyn = ((phi + phi.conj().T)/2) * (ry/bohr**2)/np.sqrt(mass[:, None]*mass)
    eigenvalues, vec = np.linalg.eigh(dyn)
    omega = np.sign(eigenvalues)*np.sqrt(abs(eigenvalues))
    compare("signed_THz", result["signed_frequency_THz"], omega/(2*np.pi*1e12))
    # Sum |g|² within a degenerate eigenspace before comparing; phases inside it are arbitrary.
    groups = np.split(np.arange(6), np.flatnonzero(np.diff(omega/(2*np.pi*1e12)) > 0.01)+1)
    for group in groups:
        if (omega[group] > 0).all():
            zpf = vec[:, group]*np.sqrt(hbar/(2*mass[:, None]*omega[group]))/bohr
            coupling = np.einsum("iv,ikmn->vkmn", zpf, np.array(vertices_fd))
            compare("mode_group_abs_g_Ry", np.linalg.norm(result["g_Ry"][group], axis=0),
                    np.linalg.norm(coupling, axis=0))
    limits = {"field_Ry/Bohr": 1.5e-4, "density": 2e-6, "P": 8e-6, "W": 8e-6, "D_Ry/Bohr": 2e-6,
              "Phi_Ry/Bohr2": 1e-6, "adjoint_D": 2e-10, "signed_THz": 0.005, "mode_group_abs_g_Ry": 1e-6}
    for name, value in errors.items():
        print(f"{name:24s} {value:.8g}  (limit {limits[name]:g})")
    if any(errors[key] > limit or not np.isfinite(errors[key]) for key, limit in limits.items()):
        raise AssertionError("Finite-difference check failed")
    save_result(work/"q-third.npz", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Directory for SCFs and q-third.npz")
    parser.add_argument("--pp-orb", type=Path, help="ABACUS tests/PP_ORB")
    parser.add_argument("--abacus", help="ABACUS executable for the reference SCFs")
    parser.add_argument("--libxc")
    parser.add_argument("--step", type=float, help="Displacement in Bohr (LDA 0.001, DDH 0.0005)")
    parser.add_argument("--ddh", action="store_true", help="Generate PBE0 reference with 32%% full-range exchange")
    parser.add_argument("--reuse", action="store_true", help="Check existing SCFs generated with the same step")
    args = parser.parse_args()
    if args.step is None:
        args.step = 5e-4 if args.ddh else 1e-3
    if not np.isfinite(args.step) or args.step <= 0:
        parser.error("--step must be positive")
    if not args.reuse:
        executable = shutil.which(args.abacus or "abacus")
        if executable is None or args.pp_orb is None:
            parser.error("Supply --abacus and --pp-orb to generate reference SCFs")
        generate(args.work, Path(executable).resolve(), args.pp_orb.resolve(), args.step, args.ddh)
    check(args.work, args.step, args.libxc, args.ddh)


if __name__ == "__main__":
    main()
