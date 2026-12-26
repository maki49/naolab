"""Run independent ABACUS and naolab ground states from the same inputs."""
import argparse
from pathlib import Path
import re
import subprocess

import numpy as np

from abacus_io import (cell_geometry, load_orbitals, native_tables, read_cube, read_gamma_wavefunctions, read_input,
                       read_k_mesh, read_k_wavefunctions, read_stru)
from ao import overlap_matrices
from ao.spinor import spin_diagonal
from linalg.parallel import get_comm, root_call
from dft import run_scf


ROOT = Path(__file__).resolve().parents[2]
CASES = ("h2", "water", "si")


def si_input(case, *, hybrid=False, nbands=8):
    """Diamond Si for paired DFT/LR symmetry tests. Use a full Gamma mesh for exchange."""
    si = ROOT/"dft/examples/si"
    inp = (si/"INPUT").read_text().replace("../../../tests/PP_ORB", str(ROOT/"tests/PP_ORB"))
    kpt = (si/"KPT").read_text()
    if hybrid:
        inp = inp.replace("functional pbe", "functional pbe0")
        ddh = (ROOT/"dfpt/examples/h2-ddh/INPUT").read_text().splitlines(keepends=True)
        inp += "".join(line for line in ddh if line.startswith("exx_"))
        kpt = kpt.replace("MP", "Gamma")
    (case/"INPUT").write_text(inp.replace("nbands 8", f"nbands {nbands}"))
    (case/"KPT").write_text(kpt)
    (case/"STRU").write_bytes((si/"STRU").read_bytes())


def prepare(case, name, pp_orb=None, *, forces=False):
    """Create inputs only. Reference output lives in a separate directory."""
    case.mkdir(parents=True)
    pp = ROOT/"tests/PP_ORB"
    if name in ("h3", "h3-y"):
        source = ROOT/"dft/examples/h3"
        fields = read_input(source/"INPUT")
        if name == "h3-y":
            fields.pop("nupdown")
            fields.update(nspin=4, noncolin=1, nbands=6)
    elif name == "si-soc-gamma":
        source = ROOT/"dft/examples/si-soc"
        fields = read_input(source/"INPUT")
        pp = (source/fields["pseudo_dir"]).resolve()
    elif name in ("si", "si-core", "al", "si-soc", "si-soc-core"):
        if name in ("si-core", "al", "si-soc-core"):
            pp = pp_orb.resolve()
        elif name.startswith("si-soc"):
            pp = ROOT/"pyabacus-int/tests/PP_ORB"
        source = ROOT/"dft/examples/si"
        fields = read_input(source/"INPUT")
        if name.startswith("si-soc"):
            fields.update(nspin=4, lspinorb=1, noncolin=1, nbands=16)
    else:
        source = ROOT/"dfpt/examples/h2"
        fields = read_input(source/"INPUT")
        fields.pop("cal_force")
        if name == "h-spin":
            fields.update(nspin=2, nupdown=.6, nbands=5, smearing_method="fd",
                          smearing_sigma=.075, dft_functional="pbe")
        if name == "water":
            source = ROOT/"tests/08_RI/lr_tddft_lda_s1_gamma"
            fields.update(nbands=10, gamma_only=1, dft_functional="pbe", ecutwfc=10,
                          nx=64, ny=64, nz=64, mixing_beta=.4)
    if name == "al":
        fields.update(nbands=10, smearing_method="fd", smearing_sigma=.025)
    if name in ("hf", "pbe0", "hse"):
        fields.update(dft_functional=name, nbands=6, exx_real_number=1, exx_separate_loop=0,
                      exx_ccp_rmesh_times=1.5, exx_c_threshold=0, exx_v_threshold=0,
                      exx_dm_threshold=0, exx_c_grad_threshold=0, exx_v_grad_threshold=0,
                      mixing_beta=.4, gamma_only=int(name == "pbe0"))
    fields.update(suffix="test", pseudo_dir=pp, orbital_dir=pp, scf_thr="1e-10",
                  out_wfc_lcao=1, out_chg="1 12", ks_solver="scalapack_gvx")
    if forces:
        fields["cal_force"] = 1
    data = "INPUT_PARAMETERS\n" + "".join(f"{key} {val}\n" for key, val in fields.items())
    (case/"INPUT").write_text(data)
    for f in ("KPT", "STRU"):
        (case/f).write_bytes((source/f).read_bytes())
    if name in ("hf", "pbe0", "hse"):
        path = case/"STRU"
        path.write_text(path.read_text().replace("PBE2PZ", "PBE").replace("1s.orb", "2s1p.orb")
                        .replace("4.760420985697", "4.96"))
        if name != "pbe0":
            (case/"KPT").write_text("K_POINTS\n0\nGamma\n3 1 1 0 0 0\n")
    if name == "h-spin":
        head = (case/"STRU").read_text().split("Cartesian")[0]
        head = head.replace("1s.orb", "2s1p.orb").replace("PBE2PZ", "PBE")
        (case/"STRU").write_text(head+"Cartesian\nH\n1.0\n1\n3.95 4.1 4.05 1 1 1\n")
    if name == "h3-y":
        path = case/"STRU"
        path.write_text(path.read_text().replace("mag 0.2", "mag 0.2 angle1 90 angle2 90")
                       .replace("mag -0.2", "mag -0.2 angle1 90 angle2 90").replace("mag 1", "mag 0 1 0"))
    if name.startswith("si") and name != "si-soc-gamma":
        path = case/"STRU"
        pseudo = {"si": "Si_ONCV_PBE-1.0.upf", "si-core": "Si_dojo_nsoc.upf",
                  "si-soc-core": "Si_dojo_soc.upf"}.get(name, "Si_ONCV_PBE_FR-1.1.upf")
        stru = path.read_text().replace("Si_ONCV_PBE-1.0.upf", pseudo)
        if forces:
            # Break the site symmetry so all three force components are nonzero.
            stru = stru.replace("0.25 0.25 0.25", "0.263 0.257 0.246")
        path.write_text(stru)
    if name == "al":
        (case/"KPT").write_text("K_POINTS\n0\nGamma\n3 3 3 0 0 0\n")
        (case/"STRU").write_text("""ATOMIC_SPECIES
Al 26.98 Al.PD04.PBE.UPF
NUMERICAL_ORBITAL
Al_gga_8au_100Ry_4s4p1d.orb
LATTICE_CONSTANT
7.65
LATTICE_VECTORS
0 .5 .5
.5 0 .5
.5 .5 0
ATOMIC_POSITIONS
Direct
Al
0
1
0 0 0 1 1 1
""")


def generate(work, executable, cases, pp_orb, *, forces=False):
    for name in cases:
        ref = work/name/"abacus"
        prepare(ref, name, pp_orb, forces=forces)
        with (ref/"scf.log").open("w") as stream:
            subprocess.run([executable], cwd=ref, stdout=stream, stderr=subprocess.STDOUT, check=True)


def compare(work, name, comm, device, libxc, pp_orb=None, *, forces=False):
    case = work/name/"inputs"
    root_call(comm, lambda: prepare(case, name, pp_orb, forces=forces) if not case.exists() else None)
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
    if data["exx_alpha"]:
        exx = float(re.findall(r"^\s*E_exx\s+(\S+)", log, re.MULTILINE)[-1])
        np.testing.assert_allclose(data["exx_Ry"], exx, atol=1e-6, rtol=0)
    k, w = read_k_mesh(out)
    dk = k-data["kpoints"]
    np.testing.assert_allclose(dk, np.rint(dk), atol=1e-8, rtol=0)
    np.testing.assert_allclose(w, data["weights"], atol=1e-8, rtol=0)
    if data["nspin"] == 4:
        bands = [read_k_wavefunctions(out/f"wfk{i+1}s4_nao.txt") for i in range(len(k))]
        reference = np.array([b[1] for b in bands])
        occ = np.array([b[2] for b in bands])/w[:, None]
        ref_density = read_cube(out/"chgs1.cube")
        moments = np.array([read_cube(out/f"chgs{s}.cube") for s in (2, 3, 4)])
        np.testing.assert_allclose(data["magnetization_density"], moments, atol=2e-7, rtol=0)
    elif data["nspin"] == 2:
        channels = [[read_k_wavefunctions(out/f"wfk{i+1}s{s}_nao.txt") for i in range(len(k))]
                    for s in (1, 2)]
        reference = np.array([[b[1] for b in bands] for bands in channels])
        occ = np.array([[b[2] for b in bands] for bands in channels])/w[:, None]
        ref_density = np.array([read_cube(out/f"chgs{s}.cube") for s in (1, 2)])
        np.testing.assert_allclose(data["density"], data["spin_density"].sum(axis=0), atol=1e-12)
        np.testing.assert_allclose(data["magnetization"], data["nupdown"], atol=1e-10)
    else:
        if (out/"wf_nao.txt").exists():
            bands = [read_gamma_wavefunctions(out/"wf_nao.txt")]
        else:
            bands = [read_k_wavefunctions(out/f"wfk{i+1}_nao.txt") for i in range(len(k))]
        reference = np.array([b[1] for b in bands])
        occ = np.array([b[2] for b in bands])/w[:, None]
        ref_density = read_cube(out/"chg.cube")
    np.testing.assert_allclose(data["occupations"], occ, atol=1e-6, rtol=0)
    if data["smearing_method"] != "fixed":
        def last(label):
            return float(re.findall(r"^\s*" + re.escape(label) + r"\s+(\S+)", log, re.MULTILINE)[-1])
        mu = [last("E_Fermi_up"), last("E_Fermi_dw")] if data["nupdown"] else last("E_Fermi")
        np.testing.assert_allclose(data["fermi_Ry"], mu, atol=1e-6, rtol=0)
        np.testing.assert_allclose(data["smearing_Ry"], last("E_entropy(-TS)"), atol=1e-6, rtol=0)
    stru = read_stru(case/"STRU")
    lattice, sites, species = cell_geometry(stru)
    basis = load_orbitals([Path(read_input(case/"INPUT")["orbital_dir"])/el["orb_file"] for el in stru["species"]])
    # Automatic KPT.info is rounded to eight decimals. Test orthogonality
    # at the actual input points after comparing their ordering above.
    metric = overlap_matrices(basis, lattice, sites, species, data["kpoints"])
    c = data["coefficients"]
    if data["nspin"] == 4:
        metric = spin_diagonal(metric)
        c = c.reshape(len(k), -1, c.shape[-1])
    np.testing.assert_allclose(c.conj().swapaxes(-1, -2) @ metric @ c,
                               np.broadcast_to(np.eye(c.shape[-1]), (*c.shape[:-2], c.shape[-1], c.shape[-1])),
                               atol=1e-10, rtol=0)
    rho = data["density"]
    ne = abs(np.linalg.det(lattice))*rho.mean()
    np.testing.assert_allclose(ne, data["nelec"], atol=1e-10, rtol=0)
    errors = [abs(data["energy_Ry"]-energy), np.max(abs(data["eigenvalues_Ry"]-reference)),
              np.max(abs(data.get("spin_density", rho)-ref_density))]
    extra = ""
    if forces:
        native = native_tables(log, "TOTAL-FORCE (eV/Angstrom)", len(sites))[-1]
        raw = data["forces_Ry_per_bohr"]*(13.605698/.5291770)
        # ABACUS removes the average drift from the printed forces.
        diff = np.max(abs(raw-raw.mean(axis=0)-native))
        extra = f"   max |ΔF| {diff:.3e} eV/Å"
        np.testing.assert_allclose(raw-raw.mean(axis=0), native, atol=1e-5, rtol=0)
        # Where available, restore the logged drift. This also checks
        # one-atom cells, whose printed force is identically zero.
        net = re.findall(r"Net force vector \(eV/Ang\)\s*=\s*\[([^]]+)\]", log)
        if net:
            unshifted = native + np.fromstring(net[-1], sep=",")/len(sites)
            np.testing.assert_allclose(raw, unshifted, atol=1e-5, rtol=0)
            extra += f"   raw {np.max(abs(raw-unshifted)):.3e} eV/Å"
    if not comm.rank:
        print(f"{name}   steps {data['iterations']}   E {data['energy_Ry']:.11f} Ry   "
              f"|ΔE| {errors[0]:.3e}   max |Δε| {errors[1]:.3e}   max |Δρ| {errors[2]:.3e}{extra}", flush=True)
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
    parser.add_argument("--nlcc-pp-orb", type=Path, help="Include Si NLCC and metallic Al using ABACUS tests/PP_ORB")
    parser.add_argument("--spin", action="store_true", help="Include collinear H3 and spin-constrained PBE hydrogen")
    parser.add_argument("--forces", action="store_true", help="Check forces and displace Si off symmetry")
    parser.add_argument("--soc", action="store_true", help="Check spinor H3 and fully relativistic silicon")
    parser.add_argument("--hybrid", action="store_true", help="Check HF, PBE0 and HSE on stretched hydrogen")
    args = parser.parse_args()
    cases = CASES + (("si-core", "al") if args.nlcc_pp_orb else ())
    if args.spin:
        cases += ("h3", "h-spin")
    if args.hybrid:
        cases += ("hf", "pbe0", "hse")
    if args.soc:
        cases += ("h3-y", "si-soc-gamma", "si-soc")
        if args.nlcc_pp_orb:
            cases += ("si-soc-core",)
    comm = get_comm()
    if args.abacus:
        if comm.size != 1:
            parser.error("Generate references in serial, then pass --reuse under MPI")
        generate(args.work, args.abacus.resolve(), cases, args.nlcc_pp_orb, forces=args.forces)
    for name in cases:
        compare(args.work, name, comm, args.device, args.libxc, args.nlcc_pp_orb, forces=args.forces)
