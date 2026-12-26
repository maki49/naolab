"""Check one complex Si SOC response against two independent frozen-phonon SCFs."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyabacus.ModuleGint import LocalIonicPotential

from abacus_io import read_input, read_stru
from ao.spinor import spin_diagonal
from ao.test.sampled import project_field, sample_bloch
from ao.two_center import bloch_block
from periodic.bloch import FourierGrid
from periodic.images import image_phases
from xc.core import CoreCharge
from xc.fields import SpinorXC
from dft import run_scf
from dfpt.ground import GroundState
from dfpt.phonons import ForceResponse
from dfpt.response import WaveVector


EXAMPLE = Path(__file__).resolve().parents[1]/"examples/si-soc"


def fixed_kb(g, partner, shift):
    """Move the second Si projector centre, holding every AO at equilibrium."""
    tables = g.tables
    beta = g.sites[1] + [shift, 0., 0.]
    reach = tables.basis.rcut_max() + tables.beta.rcut_max()
    blocks = []
    for site in g.sites:
        r, phase = image_phases(g.lattice, beta-site, reach, g.k)
        values, _ = bloch_block(tables.b, tables.orbitals[0], tables.projector_channels[0],
                                r, phase, gradients=False)
        blocks.append(values)
    b = spin_diagonal(np.concatenate(blocks, axis=1))
    return b[partner] @ tables.info[0].coupling @ b.conj().swapaxes(-1, -2)


def displaced_scf(case, g, shift):
    """A real cosine displacement in a three-cell Gamma supercell."""
    cells = np.arange(3)
    lattice = g.lattice.copy()
    lattice[0] *= 3
    sites = (g.sites + np.outer(cells, g.lattice[0])[:, None, :]).reshape(6, 3)
    sites[1::2, 0] += shift*np.cos(2*np.pi*cells/3)
    inputs = read_input(EXAMPLE/"INPUT")
    inputs.update(pseudo_dir=g.upf[0].parent, orbital_dir=g.orbitals[0].parent,
                  nx=3*g.mesh[0], nbands=3*g.no+1)
    (case/"INPUT").write_text("INPUT_PARAMETERS\n"+"".join(f"{k} {v}\n" for k, v in inputs.items()))
    (case/"KPT").write_text("K_POINTS\n0\nGamma\n1 1 1 0 0 0\n")
    (case/"STRU").write_text(
        f"ATOMIC_SPECIES\nSi {g.masses[0]} {g.upf[0].name}\nNUMERICAL_ORBITAL\n{g.orbitals[0].name}\n"
        "LATTICE_CONSTANT\n1.0\nLATTICE_VECTORS\n"
        + "".join(" ".join(map(str, row))+"\n" for row in lattice)
        + "ATOMIC_POSITIONS\nCartesian\nSi\n0.0\n6\n"
        + "".join(" ".join(map(str, row))+" 1 1 1\n" for row in sites))
    state = run_scf(case, forces=True)
    if not state["converged"]:
        raise RuntimeError("Displaced supercell did not converge")
    c = state["coefficients"][0].reshape(-1, inputs["nbands"])[:, :3*g.no]
    e = state["eigenvalues_Ry"][0, :3*g.no]
    p, w = c @ c.conj().T, (c*e) @ c.conj().T
    mesh, species = tuple(state["mesh"]), list(state["species"])
    fft = FourierGrid(mesh, lattice, g.cutoff, np.zeros(3))
    ions = LocalIonicPotential(lattice, sites, species, mesh, g.upf, g.cutoff, pseudo_rcut=g.rcut)
    core = CoreCharge(fft, 3*g.volume, g.upf, g.rcut).density(sites, species) if g.nlcc else 0.
    rho = state["density"]
    fields = np.concatenate((rho[None], state["magnetization_density"]))
    vxc = SpinorXC(fields, core, fft, g.functional).v[0]
    v = ions.field + fft.hartree(rho).real.reshape(mesh) + vxc
    return p, w, rho, v, state["forces_Ry_per_bohr"]


def check(case, step, upf):
    source = EXAMPLE
    if upf is not None:
        inputs = read_input(EXAMPLE/"INPUT")
        inputs.update(pseudo_dir=upf.parent, orbital_dir=(EXAMPLE/inputs["orbital_dir"]).resolve())
        original = read_stru(EXAMPLE/"STRU")["species"][0]["pp_file"]
        (case/"INPUT").write_text("INPUT_PARAMETERS\n"+"".join(f"{k} {v}\n" for k, v in inputs.items()))
        (case/"STRU").write_text((EXAMPLE/"STRU").read_text().replace(original, upf.name))
        (case/"KPT").write_bytes((EXAMPLE/"KPT").read_bytes())
        source = case
    g = GroundState.from_scf(run_scf(source))
    wave = WaveVector(g, [1/3, 0., 0.])
    response = wave.solve(1, 0, tol=1e-10)
    column = ForceResponse(wave).column(1, 0, response, step)
    plus, minus = (displaced_scf(case, g, sign*step) for sign in (1, -1))
    dp, dw, dn, dv, df = ((a-b)/(2*step) for a, b in zip(plus, minus))
    # Select the +q component of a real cosine. Its amplitude is half the imposed shift.
    cells = np.arange(3)
    phase = np.exp(-2j*np.pi*cells/3)
    def component(x):
        return (2/3)*phase @ x.reshape(3, -1)

    chi = sample_bloch(g.grid.integrator, g.k, g.grid.npoints)[0]
    u = np.array([spin_diagonal(np.kron(np.exp(2j*np.pi*k[0]*cells)[:, None], np.eye(chi.shape[-1])))
                  for k in g.k])/np.sqrt(3)
    def unfold(matrix):
        return 2*u[wave.partner].conj().swapaxes(-1, -2) @ matrix @ u

    field = component(dv)
    b = (fixed_kb(g, wave.partner, step) - fixed_kb(g, wave.partner, -step))/(2*step)
    for k, K in enumerate(wave.partner):
        b[k] += spin_diagonal(project_field(chi[K], field, chi[k], g.dv))
    vertex = g.c[wave.partner].conj().swapaxes(-1, -2) @ b @ g.c
    for name, value, reference, tol in (
            ("P", response.dp, unfold(dp), 1e-6), ("W", response.dw, unfold(dw), 1e-6),
            ("density", response.density, component(dn), 1e-7),
            ("field_Ry/Bohr", response.field, field, 2e-5),
            ("D_Ry/Bohr", response.D, vertex, 1e-6), ("Phi_Ry/Bohr2", column, -component(df), 1e-6)):
        print(f"{name:20s} {np.max(abs(value-reference)):.6g}")
        np.testing.assert_allclose(value, reference, atol=tol, rtol=0, err_msg=name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upf", type=Path, help="Alternative fully relativistic Si UPF, e.g. Si_dojo_soc.upf")
    parser.add_argument("--step", type=float, default=1e-4, help="Displacement amplitude in Bohr")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        check(Path(tmp), args.step, args.upf.resolve() if args.upf else None)
