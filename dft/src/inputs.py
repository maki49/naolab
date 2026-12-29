"""ABACUS inputs for neutral LCAO calculations."""
from copy import copy
from pathlib import Path

import numpy as np
from scipy.fft import next_fast_len

from abacus_io import cell_geometry, read_input, read_stru, read_upf_header
from xc.core import has_core
from xc.hybrids import HYBRIDS, hybrid
from .occupations import smearing_settings


def read_kpoints(path):
    """Return an unreduced ABACUS mesh in fractional coordinates and unit-sum weights."""
    rows = [line.partition("#")[0].partition("//")[0].split() for line in path.read_text().splitlines()]
    rows = [row for row in rows if row]
    if len(rows) < 4 or rows[0][0].upper() not in ("K_POINTS", "KPOINTS"):
        raise ValueError(f"Invalid KPT file {path}")
    nk, kind = int(rows[1][0]), rows[2][0].lower()
    if nk == 0 and kind in ("gamma", "mp", "monkhorst-pack"):
        mesh = np.array(rows[3][:3], int)
        shift = np.array(rows[3][3:6], float) if len(rows[3]) > 3 else np.zeros(3)
        if mesh.size != 3 or shift.size != 3 or np.any(mesh <= 0):
            raise ValueError("Specify three positive mesh dimensions and three optional shifts")
        # ABACUS enumerates x fastest and uses half-step shifts for MP.
        points = np.indices(mesh[::-1])[::-1].reshape(3, -1).T
        if kind != "gamma":
            shift = (shift + 1 - mesh)/2
        k, w = (points + shift)/mesh, np.ones(len(points))
        k[abs(k) < 1e-10] = 0.
    elif nk > 0 and kind == "direct":
        raw = np.array([row[:4] for row in rows[3:3+nk]], float)
        if raw.shape != (nk, 4):
            raise ValueError(f"Expected {nk} Direct k points with weights")
        k, w = raw[:, :3], raw[:, 3]
    else:
        raise ValueError("Use Gamma or Monkhorst-Pack mesh, or explicit weighted Direct points")
    if not (np.isfinite(k).all() and np.isfinite(w).all() and (w > 0).all()):
        raise ValueError("Require finite k points with positive weights")
    return k, w/w.sum()


def _mesh(inp, lattice, cutoff):
    mesh = tuple(int(inp.get(key, 0)) for key in ("nx", "ny", "nz"))
    if not any(mesh):
        # Bound all reciprocal lattice vectors with |G|² <= cutoff.
        limits = np.floor(np.sqrt(cutoff)*np.linalg.norm(lattice, axis=1)/(2*np.pi)).astype(int)
        return tuple(next_fast_len(2*n+1, real=True) for n in limits)
    if min(mesh) <= 0:
        raise ValueError("Supply all of nx, ny, nz as positive integers")
    return mesh


def _moment(value):
    """Cartesian magnetic moment in Bohr magnetons. STRU angles are in degrees."""
    if np.isscalar(value):
        return 0., 0., value
    kind, data = value
    if kind == "Cartesian":
        return data
    if kind != "Spherical":
        raise ValueError(f"Unrecognized moment representation {kind}")
    theta, phi = np.deg2rad(data[1:])
    return data[0]*np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])


def read_system(case):
    """Parse INPUT, STRU and optional KPT, resolving paths relative to case."""
    case = Path(case).resolve()
    inp = read_input(case/"INPUT")
    structure = read_stru(case/inp.get("stru_file", "STRU"))
    gamma = inp.get("gamma_only", "0").lower() in ("1", "true", "t", ".true.")
    mesh = None if gamma else read_kpoints(case/inp.get("kpoint_file", "KPT"))
    return System(inputs=inp, structure=structure, kpoints=mesh, base=case)


class System:
    """Full k mesh and fixed-cell LCAO inputs. Geometry in Cartesian Bohr.

    Pass parsed INPUT and STRU dictionaries and (fractional k, weights).
    With no mesh the in-memory default is Gamma. System(path) is retained
    for existing callers. Only orbital and UPF data require external files.
    """
    def __init__(self, case=None, *, inputs=None, structure=None, kpoints=None, base="."):
        if case is not None:
            if inputs is not None or structure is not None or kpoints is not None:
                raise ValueError("Choose a directory or in-memory inputs")
            self.__dict__.update(vars(read_system(case)))
            return
        if structure is None:
            raise ValueError("Missing structure")
        case = Path(base).resolve()
        inp = {key.lower(): str(value) for key, value in (inputs or {}).items()}
        stru = structure
        if inp.get("calculation", "scf").lower() not in ("scf", "relax") or inp.get("basis_type", "lcao").lower() != "lcao":
            raise ValueError("Expected calculation scf or relax and basis_type lcao")
        off = ("0", "f", "false", ".false.")
        self.lr_defaults = {key: " ".join(map(str, np.atleast_1d(value)))
                            for key, value in (inputs or {}).items() if key in ("nocc", "nvirt", "lr_unrestricted")}
        self.cal_force = inp.get("cal_force", "0").lower() not in off
        self.symmetry = int(inp.get("symmetry", -1))
        self.exx_symmetry_realspace = inp.get("exx_symmetry_realspace", "0").lower() not in off
        for key in ("dft_plus_u", "efield_flag", "gate_flag", "dip_cor_flag",
                    "imp_sol", "deepks_scf", "nbspline", "constrained_dft", "ocp"):
            if inp.get(key, "0").lower() not in off:
                raise ValueError(f"Unsupported SCF option {key}")
        self.nspin = int(inp.get("nspin", 1))
        self.spinor = self.nspin == 4
        self.degeneracy = 2 if self.nspin == 1 else 1
        self.soc = inp.get("lspinorb", "0").lower() not in off
        self.noncolin = inp.get("noncolin", "0").lower() not in off
        if self.spinor != (self.soc or self.noncolin):
            raise ValueError("Set nspin 4 together with lspinorb or noncolin")
        if self.soc and float(inp.get("soc_lambda", 1)) != 1:
            raise ValueError("Only full SOC strength (soc_lambda 1) is supported")
        self.nupdown = float(inp.get("nupdown", 0))
        if self.nspin not in (1, 2, 4) or inp.get("vdw_method", "none").lower() != "none":
            raise ValueError("Use nspin 1, 2 or 4 without dispersion corrections")
        self.smearing, self.width = smearing_settings(inp)
        if float(inp.get("kspacing", 0)) != 0:
            raise ValueError("Specify a KPT file instead of kspacing")

        self.lattice, self.sites, self.species = cell_geometry(stru)
        if (self.lattice.shape != (3, 3) or not np.isfinite(self.lattice).all()
                or abs(np.linalg.det(self.lattice)) < 1e-12):
            raise ValueError("Expected a nonsingular lattice")
        self.sites = self._positions(self.sites)
        elements = stru["species"]
        moves = np.array([a.get("m", (1, 1, 1)) for el in elements for a in el["atom"]])
        if moves.shape != self.sites.shape or not np.isin(moves, [0, 1]).all():
            raise ValueError("Expected three movement flags (0 or 1) per atom")
        self.movable = moves.astype(bool)
        self.symbols = [elements[it]["symbol"] for it in self.species]
        self.masses = np.array([elements[it]["mass"] for it in self.species], float)
        self.orbitals = [case/inp.get("orbital_dir", ".")/el["orb_file"] for el in stru["species"]]
        self.upf = [case/inp.get("pseudo_dir", ".")/el["pp_file"] for el in stru["species"]]
        for path in self.orbitals + self.upf:
            if not path.is_file():
                raise FileNotFoundError(path)
        headers = [read_upf_header(path) for path in self.upf]
        for header, path in zip(headers, self.upf):
            if header.get("pseudo_type") != "NC":
                raise ValueError(f"Use a norm-conserving UPF2: {path}")
        if self.soc != any(h.get("has_so", "F").strip().lower() not in off for h in headers):
            raise ValueError("Use lspinorb 1 with at least one fully relativistic NC UPF2")
        self.nlcc = any(has_core(p) for p in self.upf)
        self.charges = np.array([float(h["z_valence"]) for h in headers])[self.species]
        self.ne = round(self.charges.sum())
        nelec = float(inp.get("nelec", 0)) or self.ne
        if (self.ne <= 0 or abs(self.ne-self.charges.sum()) > 1e-8
                or abs(nelec-self.ne) > 1e-8 or float(inp.get("nelec_delta", 0)) != 0):
            raise ValueError("A neutral cell with an integer electron count is required")
        self.populations = np.array([self.ne])
        self.initial = self.charges[None]
        if self.nspin == 2:
            moments = np.array([atom.get("mag", el["mag_each"]) for el in elements for atom in el["atom"]], float)
            if not np.all(np.isfinite(moments)) or np.any(abs(moments) > self.charges):
                raise ValueError("Initial moments must be finite and bounded by each atom's valence")
            self.initial = (self.charges + np.array([[1.], [-1.]])*moments)/2
            self.populations = (self.ne + np.array([self.nupdown, -self.nupdown]))/2
        if self.spinor:
            moments = np.array([_moment(a.get("mag", e["mag_each"])) for e in elements for a in e["atom"]])
            if not np.isfinite(moments).all() or np.any(np.linalg.norm(moments, axis=1) > self.charges+1e-12):
                raise ValueError("Invalid initial spin vector or magnitude greater than atom valence")
            if not self.noncolin:
                moments[:, :2] = 0.
            self.initial = np.vstack((self.charges, moments.T))
            self.spin_axis = None
            gga_grad = int(inp.get("gga_grad", 0))
            if gga_grad not in (0, 1):
                raise ValueError("Supported noncollinear gga_grad values are 0 and 1")
            if gga_grad == 0 and np.linalg.matrix_rank(moments) == 1:
                axis = moments[np.argmax(np.linalg.norm(moments, axis=1))]
                self.spin_axis = axis/np.linalg.norm(axis)
        if not abs(self.nupdown) <= self.ne or (self.nspin != 2 and self.nupdown):
            raise ValueError("A nonzero nupdown requires nspin 2 and |nupdown| <= nelec")
        if self.smearing == "fixed" and np.any(self.populations % self.degeneracy):
            raise ValueError("Fixed occupations require integer band counts. Use smearing or set nupdown")
        xc = inp.get("dft_functional", "default").lower().replace("-", "_")
        if xc == "default":
            names = {h["functional"].strip().lower() for h in headers}
            if len(names) != 1:
                raise ValueError("Choose dft_functional explicitly when the UPFs disagree")
            xc, = names
        self.functional = {"pz": "lda", "slapznogxnogc": "lda", "slapwpbxpbc": "pbe", "hse06": "hse"}.get(xc, xc)
        if self.functional not in ("lda", "pbe", "pbesol", *HYBRIDS):
            raise ValueError("Supported functionals are LDA (PZ), PBE, PBEsol and " + ", ".join(HYBRIDS))
        self.alpha, self.omega = 0., .11
        if self.functional in HYBRIDS:
            h = self.hybrid = hybrid(self.functional, inp)
            self.alpha, self.omega = h.scale, h.omega
            screened = not h.full and bool(h.erfc)
            extent = 1.5 if screened else (5. if self.functional in ("hf", "pbe0") else 1.)
            # Pure long-range kernels strongly suppress high-frequency
            # auxiliary modes. Differentiate the truncated metric inverse.
            inv_thr = 1.e-6 if h.full and h.full+h.erfc == 0. else -1.
            self.ri = dict(**h.ri_kernel,
                           singularity_correction=inp.get("exx_singularity_correction",
                                                          "limits" if screened else "spencer").lower(),
                           lcao_ecut=float(inp.get("lcao_ecut", inp.get("ecutwfc", 50))),
                           lcao_dk=float(inp.get("lcao_dk", .01)), lcao_dr=float(inp.get("lcao_dr", .01)),
                           lcao_rmax=float(inp.get("lcao_rmax", 30)),
                           pca_threshold=float(inp.get("exx_pca_threshold", 1.e-4)),
                           cs_inv_thr=float(inp.get("exx_cs_inv_thr", inv_thr)),
                           rmesh_times=float(inp.get("exx_ccp_rmesh_times", extent)),
                           auxiliary_files=[case/el["abfs_file"] for el in elements if "abfs_file" in el])
            self.thresholds = dict(c_threshold=float(inp.get("exx_c_threshold", 1.e-4)),
                                   v_threshold=float(inp.get("exx_v_threshold", .1)))
            self.grad_thresholds = dict(c_threshold=float(inp.get("exx_c_grad_threshold", self.thresholds["c_threshold"])),
                                        v_threshold=float(inp.get("exx_v_grad_threshold", self.thresholds["v_threshold"])))

        if kpoints is None:
            self.k, self.weights = np.zeros((1, 3)), np.ones(1)
        else:
            self.k, self.weights = (np.array(x, float, copy=True) for x in kpoints)
            if (self.weights.ndim != 1 or not self.weights.size or self.k.shape != (len(self.weights), 3)
                    or not np.isfinite(self.k).all() or not np.isfinite(self.weights).all()
                    or np.min(self.weights) <= 0):
                raise ValueError("Expected finite k points and positive weights")
            self.weights /= self.weights.sum()
        self.cutoff = float(inp.get("ecutrho", 0)) or 4*float(inp.get("ecutwfc", 50))
        self.rcut = float(inp.get("pseudo_rcut", 15))
        self.nbands = int(inp.get("nbands", 0))
        self.maxiter = int(inp.get("scf_nmax", 100))
        self.tol = float(inp.get("scf_thr", 1e-8))
        self.beta = float(inp.get("mixing_beta", .5))
        if not (self.maxiter > 0 and self.tol > 0 and self.cutoff > 0 and 0 < self.beta <= 1
                and np.isfinite((self.tol, self.cutoff)).all()):
            raise ValueError("Require positive scf_nmax, scf_thr, cutoff and 0 < mixing_beta <= 1")
        self.mesh = _mesh(inp, self.lattice, self.cutoff)

    def _positions(self, positions):
        sites = np.asarray(positions)
        if (sites.shape != (len(self.species), 3) or not len(self.species)
                or sites.dtype.kind not in "fiu" or not np.isfinite(sites).all()):
            raise ValueError("Expected finite Cartesian sites[natom,3] in Bohr")
        return sites.astype(float, copy=True)

    def with_positions(self, positions):
        """Return a new geometry, sharing the unchanged full mesh and basis data."""
        system = copy(self)
        system.sites = self._positions(positions)
        return system
