"""Run independent ABACUS and naolab ground states from the same inputs."""
import argparse
from pathlib import Path
import re
import subprocess

import numpy as np

from abacus_io import (cell_geometry, load_orbitals, read_cube, read_gamma_wavefunctions, read_input,
                       read_k_mesh, read_k_wavefunctions, read_stru)
from ao import overlap_matrices
from dft import run_scf
from lr.parallel import get_comm, root_call


ROOT = Path(__file__).resolve().parents[2]
CASES = ("h2", "water", "si")


def prepare(case, name):
    """Create inputs only. Reference output lives in a separate directory."""
    case.mkdir(parents=True)
    pp = ROOT/"tests/PP_ORB"
    if name == "si":
        source = ROOT/"dft/examples/si"
        fields = read_input(source/"INPUT")
    else:
        source = ROOT/"dfpt/examples/h2"
        fields = read_input(source/"INPUT")
        fields.pop("cal_force")
        if name == "water":
            source = ROOT/"tests/08_RI/lr_tddft_lda_s1_gamma"
            fields.update(nbands=10, gamma_only=1, dft_functional="pbe", ecutwfc=10,
                          nx=64, ny=64, nz=64, mixing_beta=.4)
    fields.update(suffix="test", pseudo_dir=pp, orbital_dir=pp, scf_thr="1e-10",
                  out_wfc_lcao=1, out_chg="1 12", ks_solver="scalapack_gvx")
    data = "INPUT_PARAMETERS\n" + "".join(f"{key} {val}\n" for key, val in fields.items())
    (case/"INPUT").write_text(data)
    for f in ("KPT", "STRU"):
        (case/f).write_bytes((source/f).read_bytes())


def generate(work, executable):
    for name in CASES:
        ref = work/name/"abacus"
        prepare(ref, name)
        with (ref/"scf.log").open("w") as stream:
            subprocess.run([executable], cwd=ref, stdout=stream, stderr=subprocess.STDOUT, check=True)


def compare(work, name, comm, device, libxc):
    case = work/name/"inputs"
    root_call(comm, lambda: prepare(case, name) if not case.exists() else None)
    if (case/"OUT.test").exists():
        raise ValueError(f"Use a clean input directory for naolab: {case}")
    data = run_scf(case, comm=comm, device=device, libxc=libxc)
    if not data["converged"]:
        raise RuntimeError(f"{name} failed to converge, residual {data['residual']}")
    out = work/name/"abacus"/"OUT.test"
    log = (out/"running_scf.log").read_text()
    if "#SCF IS CONVERGED#" not in log:
        raise RuntimeError(f"Unconverged ABACUS reference for {name}")
    energy = float(re.findall(r"^\s*E_KohnSham\s+(\S+)", log, re.MULTILINE)[-1])
    k, w = read_k_mesh(out)
    dk = k-data["kpoints"]
    np.testing.assert_allclose(dk, np.rint(dk), atol=1e-8, rtol=0)
    np.testing.assert_allclose(w, data["weights"], atol=1e-8, rtol=0)
    if (out/"wf_nao.txt").exists():
        bands = [read_gamma_wavefunctions(out/"wf_nao.txt")]
    else:
        bands = [read_k_wavefunctions(out/f"wfk{i+1}_nao.txt") for i in range(len(k))]
    reference = np.array([b[1] for b in bands])
    ref_density = read_cube(out/"chg.cube")
    stru = read_stru(case/"STRU")
    lattice, sites, species = cell_geometry(stru)
    basis = load_orbitals([ROOT/"tests/PP_ORB"/el["orb_file"] for el in stru["species"]])
    metric = overlap_matrices(basis, lattice, sites, species, k)
    c = data["coefficients"]
    np.testing.assert_allclose(c.conj().swapaxes(-1, -2) @ metric @ c,
                               np.broadcast_to(np.eye(c.shape[2]), (len(k), c.shape[2], c.shape[2])),
                               atol=1e-10, rtol=0)
    rho = data["density"]
    ne = abs(np.linalg.det(lattice))*rho.mean()
    np.testing.assert_allclose(ne, data["nelec"], atol=1e-10, rtol=0)
    errors = [abs(data["energy_Ry"]-energy), np.max(abs(data["eigenvalues_Ry"]-reference)),
              np.max(abs(rho-ref_density))]
    if not comm.rank:
        print(f"{name}   steps {data['iterations']}   E {data['energy_Ry']:.11f} Ry   "
              f"|ΔE| {errors[0]:.3e}   max |Δε| {errors[1]:.3e}   max |Δρ| {errors[2]:.3e}", flush=True)
    if not np.all(np.array(errors) < [5e-6, 1e-6, 2e-7]):
        raise AssertionError(f"{name} disagrees with ABACUS: {errors}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("build/dft-reference"))
    reference = parser.add_mutually_exclusive_group(required=True)
    reference.add_argument("--abacus", type=Path, help="Generate references with this executable")
    reference.add_argument("--reuse", action="store_true", help="Read existing ABACUS references")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--libxc")
    args = parser.parse_args()
    comm = get_comm()
    if args.abacus:
        if comm.size != 1:
            parser.error("Generate references in serial, then pass --reuse under MPI")
        generate(args.work, args.abacus.resolve())
    for name in CASES:
        compare(args.work, name, comm, args.device, args.libxc)
