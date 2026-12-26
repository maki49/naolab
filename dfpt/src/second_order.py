"""Two-phonon vertices by supercell displacements (Dai & Giustino, PRB 114, 245106).

Cartesian D2 is a Hessian. The mode matrix g2 includes the Taylor factor 1/2.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.constants import angstrom, physical_constants

from abacus_io import read_upf_header, save_result
from ao.two_center import bloch_block
from periodic.images import image_phases
from periodic.mesh import k_partners
from ri.options import add_low_rank_argument
from dft import run_scf
from .ground import GroundState
from .phonons import Supercell, inverse_sqrt_mass


DEFAULT_STEP = .02 * angstrom / physical_constants["Bohr radius"][0]


def _rows(x):
    return "".join(" ".join(map(str, row))+"\n" for row in x)


class FiniteDisplacements:
    """SCF in a diagonal supercell, projections on the equilibrium KS orbitals.

    q is the complete Gamma-centred phonon mesh in any order. The electronic
    mesh may be finer. step is a Cartesian displacement in Bohr.
    """

    def __init__(self, ground, q, *, step=DEFAULT_STEP, scf_tol=1e-11, maxiter=100,
                 mixing=.4, max_cells=64):
        self.g = g = ground
        q = np.asarray(q)
        if (q.ndim != 2 or q.shape[1] != 3 or not len(q) or q.dtype.kind not in "fiu"
                or not np.isfinite(q).all()):
            raise ValueError("Expected finite real q[N,3]")
        self.q = q = q.astype(float, copy=False)
        if not (0 < step < np.inf and 0 < scf_tol < np.inf and maxiter >= 1 and 0 < mixing <= 1):
            raise ValueError("Invalid displacement step or SCF controls")
        n = len(q)
        if n > max_cells:
            raise ValueError(f"Need {n} supercell copies, exceeding max_cells={max_cells}")
        indices = np.rint(q*n).astype(int) % n
        self.repeat = rep = np.array([len(np.unique(col)) for col in indices.T])
        if (np.prod(rep) != n or len(np.unique(indices, axis=0)) != n
                or np.max(abs(q*rep-np.rint(q*rep))) > 3e-8):
            raise ValueError("Use a full Gamma-centred rectangular q mesh")
        self.plus = np.array([k_partners(q, np.ones(n)/n, t) for t in q])
        self.partner = np.array([k_partners(g.k, g.weights, t) for t in q])
        self.sc = Supercell(g, rep)
        self.cells = self.sc.cells
        self.phase = np.exp(2j*np.pi*(q @ self.cells.T))
        self.sites = self.sc.sites.reshape(n, -1, 3)
        self.step = float(step)
        self.scf_count = 0
        self._undistorted = None
        # Use the same initial valence density for both signs. The three
        # magnetic components stay zero for time-reversal invariant spinors.
        rho = np.zeros((g.nspin, *g.mesh))
        for i, ch in enumerate(g.channels):
            rho[i] = ch.rho.reshape(g.mesh)
        self.initial = np.tile(rho, (1, *rep))
        k, group = self.sc.super_k, self.sc.groups
        weights = np.bincount(group, weights=g.weights)
        self.kpt = f"K_POINTS\n{len(k)}\nDirect\n" + _rows(np.column_stack((k, weights)))
        # run_scf also solves for the first empty band to check the gap.
        controls = dict(basis_type="lcao", dft_functional=g.functional, symmetry=-1, nspin=g.nspin,
                        smearing_method="fixed", nbands=max(g.counts)*n, ecutrho=g.cutoff,
                        pseudo_rcut=g.rcut, scf_thr=scf_tol, scf_nmax=maxiter, mixing_beta=mixing)
        controls.update(zip(("nx", "ny", "nz"), rep*g.mesh))
        if g.functional == "pbe0":
            controls["exx_fock_alpha"] = g.alpha
            # Carry the resolved RI tables and screening into every refit.
            for key in ("lcao_ecut", "lcao_dr", "lcao_dk", "lcao_rmax", "exx_singularity_correction",
                        "exx_pca_threshold", "exx_cs_inv_thr", "exx_ccp_rmesh_times",
                        "exx_c_threshold", "exx_v_threshold"):
                controls[key] = g.exchange_input[key]
        if g.nspin == 2:
            controls["nupdown"] = n*(g.counts[0]-g.counts[1])
        if g.spinor:
            controls["noncolin"] = 1
            controls["lspinorb"] = int(any(read_upf_header(p).get("has_so", "F").lower()
                                           in ("t", "true", ".true.", "1") for p in g.upf))
        self.inputs = "INPUT_PARAMETERS\n"+"".join(f"{k} {v}\n" for k, v in controls.items())
        # STRU groups atoms by species. Keep cell-major indices externally.
        self.groups = [np.flatnonzero(np.asarray(g.species) == it) for it in range(len(g.upf))]
        self.header = "ATOMIC_SPECIES\n"
        for atoms, path in zip(self.groups, g.upf):
            a = atoms[0]
            self.header += f"{g.symbols[a]} {g.masses[a]} {Path(path).resolve()}\n"
        self.header += "NUMERICAL_ORBITAL\n"+"".join(f"{Path(p).resolve()}\n" for p in g.orbitals)
        if g.alpha and g.auxiliary:
            self.header += "ABFS_ORBITAL\n"+"".join(f"{Path(p).resolve()}\n" for p in g.auxiliary)
        self.header += "LATTICE_CONSTANT\n1.0\nLATTICE_VECTORS\n"+_rows(rep[:, None]*g.lattice)
        self.header += "ATOMIC_POSITIONS\nCartesian\n"

    def _potentials(self, u):
        g = self.g
        stru = self.header
        for atoms in self.groups:
            xyz = (self.sites+u)[:, atoms].reshape(-1, 3)
            stru += f"{g.symbols[atoms[0]]}\n0\n{len(xyz)}\n"+_rows(xyz)
        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            for name, content in (("INPUT", self.inputs), ("KPT", self.kpt), ("STRU", stru)):
                (case/name).write_text(content)
            state = run_scf(case, libxc=g.libxc, initial_density=self.initial, return_potential=True,
                            low_rank_exchange=g.low_rank_exchange)
        self.scf_count += 1
        if not state["converged"]:
            raise RuntimeError(f"Displaced SCF failed at indices {np.argwhere(u).tolist()}, "
                               f"residual {state['residual']:.3g}")
        if g.spinor and np.max(abs(state["magnetization_density"])) > 1e-8:
            raise ValueError("Displacement broke the nonmagnetic spinor condition")
        v = state["local_potential_Ry"][:g.nchannels]
        # Interleaved (cell x, grid x, cell y, grid y, cell z, grid z).
        shape = np.column_stack((self.repeat, g.mesh)).ravel()
        local = v.reshape(g.nchannels, *shape).transpose(1, 3, 5, 0, 2, 4, 6).reshape(
            len(self.cells), g.nchannels, -1)
        return local, self._fixed_exchange(state, u) if g.alpha else None

    def _fixed_exchange(self, state, u):
        """Project the displaced AO operator via S(u,u)^-1 S(u,0)."""
        g, sc = self.g, self.sc
        # The SCF groups atoms by species. Bloch folding uses cell-major order.
        nao = len(g.ints.atoms)
        order = np.argsort(np.concatenate([cell*nao+np.flatnonzero(g.ints.atoms == a)
                                           for atoms in self.groups for cell in range(len(self.cells))
                                           for a in atoms]))
        f = state["exchange_potential_Ry"][:, order][:, :, order]
        if not u.any():
            return f
        s = state["overlap"][:, order][:, :, order]
        # For a stationary ket the mixed overlap equals S(u,u) exactly.
        # Only the displaced columns require two-center integrals and solves.
        t = g.tables
        offsets = np.cumsum([0]+[len(t.orbitals[it]) for it in sc.species])
        moved = np.flatnonzero(np.any(u.reshape(-1, 3) != 0, axis=1))
        cols = np.concatenate([np.arange(offsets[j], offsets[j+1]) for j in moved])
        cross = np.empty((len(s), s.shape[1], len(cols)), complex)
        start = 0
        for j in moved:
            jt = sc.species[j]
            stop = start+len(t.orbitals[jt])
            for i, (it, site) in enumerate(zip(sc.species, (self.sites+u).reshape(-1, 3))):
                reach = t.basis.rcut_max(it)+t.basis.rcut_max(jt)
                r, phase = image_phases(sc.lattice, sc.sites[j]-site, reach, sc.super_k)
                block, _ = bloch_block(t.s, t.orbitals[it], t.orbitals[jt], r, phase, gradients=False)
                cross[:, offsets[i]:offsets[i+1], start:stop] = block
            start = stop
        change = np.linalg.solve(s, cross)
        # Apply the nontrivial columns of the change of basis on both sides.
        result = f.astype(complex, copy=True)
        result[:, :, cols] = f @ change
        result[:, cols, :] = change.conj().swapaxes(-1, -2) @ result
        return result

    def _overlap(self, atom, shift):
        """<AO,k|beta,k> at a displaced projector centre with equilibrium AOs."""
        g = self.g
        t, it = g.tables, g.species[atom]
        blocks = []
        for site, jt in zip(g.sites, g.species):
            reach = t.basis.rcut_max(jt) + t.beta.rcut_max(it)
            r, phase = image_phases(g.lattice, g.sites[atom]+shift-site, reach, g.k)
            b, _ = bloch_block(t.b, t.orbitals[jt], t.projector_channels[it], r, phase, gradients=False)
            blocks.append(b)
        return g.ints.lift(np.concatenate(blocks, axis=1))

    def potential_change(self, u):
        """Return N <m,k+t|V(u)-V(0)|n,k>_sc for every t on the phonon mesh.

        u[cell,atom,axis] is real, in Bohr. The factor N cancels the BvK
        normalization of the two unit-cell orbitals in Eqs. (6) and (9).
        """
        g = self.g
        u = np.asarray(u)
        if u.shape != self.sites.shape or u.dtype.kind not in "fiu" or not np.isfinite(u).all():
            raise ValueError("Expected real finite displacements [cell,atom,axis]")
        if self._undistorted is None:
            self._undistorted = self._potentials(np.zeros_like(self.sites))
        local0, fock0 = self._undistorted
        local, fock = self._potentials(u)
        local = local-local0
        local = np.einsum("tr,rsp->tsp", self.phase.conj(), local)
        # NC nonlocal terms are additive in the individual displaced centres.
        # Cross-atom screening enters through the displaced SCF above.
        nonlocal_change = np.zeros((len(self.q), *g.ints.s.shape), complex)
        displaced = {}
        for cell, atom in np.argwhere(np.any(u != 0, axis=-1)):
            displaced.setdefault(atom, {}).setdefault(tuple(u[cell, atom]), []).append(cell)
        for atom, shifts in displaced.items():
            b0, _, d = g.ints.projectors[atom]
            b0 = g.ints.lift(b0)
            bd0 = b0 @ d
            for shift, cells in shifts.items():
                weight = self.phase[:, cells].sum(axis=1).conj()
                b = self._overlap(atom, np.asarray(shift))
                db = b-b0
                dbd = db @ d
                # Exact change (B-B0) D B† + B0 D (B-B0)†. Only the left
                # k permutation depends on the transfer, only the phase on the cell.
                bh, dbh = b.conj().swapaxes(-1, -2), db.conj().swapaxes(-1, -2)
                for t, partner in enumerate(self.partner):
                    nonlocal_change[t] += weight[t]*(dbd[partner] @ bh + bd0[partner] @ dbh)
        if g.alpha:
            # The local term already sums over cells. Undo the 1/N in the
            # normalized Bloch projection for the nonlocal operator too.
            change = fock-fock0
            for t, partner in enumerate(self.partner):
                nonlocal_change[t] += len(self.cells)*self.sc.unfold(change, partner)
        result = np.empty((len(self.q), *g.e.shape, g.e.shape[-1]), complex)
        for t, partner in enumerate(self.partner):
            blocks = []
            for ch, field in zip(g.channels, local[t]):
                v = g.grid.project(field, self.q[t])
                blocks.append(ch.c[partner].conj().swapaxes(-1, -2) @ (g.ints.lift(v)+nonlocal_change[t]) @ ch.c)
            result[t] = g.pack(blocks)
        return result

    def derivative(self, cell, i, j):
        """Return N times the (i,cell),(j,0) mixed derivative and optional first derivative.

        i and j are 3*atom+axis. Leading index is total transfer t = q+q'.
        """
        h = self.step
        nc, nat, _ = self.sites.shape
        if not (0 <= cell < nc and 0 <= i < 3*nat and 0 <= j < 3*nat):
            raise IndexError("Cell or Cartesian coordinate out of range")
        u = np.zeros_like(self.sites)
        v = np.zeros_like(u)
        u.reshape(nc, -1)[cell, i] = h
        if cell == 0 and i == j:
            plus, minus = self.potential_change(u), self.potential_change(-u)
            return (plus+minus)/h**2, (plus-minus)/(2*h)
        v.reshape(nc, -1)[0, j] = h
        mixed = (self.potential_change(u+v) + self.potential_change(-u-v)
                 - self.potential_change(u-v) - self.potential_change(v-u))
        return mixed/(4*h**2), None

    def check_response(self, i, d):
        """Require the same equilibrium state and k partners for the two phonon legs."""
        g = self.g
        if (str(d.get("functional", g.functional)) != g.functional
                or float(d.get("exx_alpha", 0.)) != g.alpha):
            raise ValueError("Inconsistent SCF functional or exchange fraction for second-order response")
        if int(d["nspin"]) != g.nspin or not np.array_equal(d["k_plus_q"], self.partner[i]):
            raise ValueError("Incompatible spin channels or k+q partners")
        for key, value in (("k", g.k), ("k_weights", g.weights), ("band_energy_Ry", g.e),
                           ("lattice_bohr", g.lattice), ("positions_bohr", g.sites), ("masses_u", g.masses)):
            if np.shape(d[key]) != np.shape(value) or not np.allclose(d[key], value, atol=1e-8, rtol=0):
                raise ValueError(f"Inconsistent {key} for second-order response")

    def cartesian(self):
        """Return D2[q,q',i,j,...] and D_fd[q,i,...] in Ry/Bohr² and Ry/Bohr."""
        n, m = len(self.q), 3*len(self.g.sites)
        tail = (*self.g.e.shape, self.g.e.shape[-1])
        first = np.empty((n, m, *tail), complex)
        return self._accumulate(tail, first=first), first

    def projected_modes(self, project, shape, omega2, eigenvectors, valid):
        """Project each electronic derivative before the cell and mode transforms.

        project(t, block) maps one operator at total transfer t to the fixed
        trailing shape. The leading phonon indices follow self.q in both the
        inputs and the returned array. The Taylor factor 1/2 is included.
        """
        z = _zero_point(self.g.masses, omega2, eigenvectors, valid)
        if len(z) != len(self.q):
            raise ValueError("Expected one set of phonon modes per momentum")
        second = self._accumulate(shape, project=project)
        return _contract(second, z, inplace=True)

    def _accumulate(self, tail, *, first=None, project=None):
        n, m = len(self.q), 3*len(self.g.sites)
        second = np.zeros((n, n, m, m, *tail), complex)
        for r, cell in enumerate(self.cells):
            reverse = np.ravel_multi_index((-cell) % self.repeat, self.repeat)
            for i in range(m):
                # Exchange (R,i,j) with (-R,j,i) and translate to the reference cell.
                for j in range(i + int(r > reverse), m):
                    d2, d1 = self.derivative(r, i, j)
                    if first is not None and d1 is not None:
                        first[:, i] = d1
                    if project is not None:
                        d2 = np.stack([project(t, block) for t, block in zip(self.q, d2)])
                        if d2.shape != (n, *tail):
                            raise ValueError("Inconsistent projected derivative shape")
                    term = self.phase[:, r].reshape(n, 1, *(1,)*len(tail))*d2[self.plus]
                    if i == j and r == reverse:
                        term *= .5
                    second[:, :, i, j] += term
                    second[:, :, j, i] += term.swapaxes(0, 1)
        return second


def _zero_point(masses, omega2, eigenvectors, valid):
    inv = inverse_sqrt_mass(masses)
    e, w2, valid = np.asarray(eigenvectors), np.asarray(omega2), np.asarray(valid, bool)
    m = len(inv)
    if (w2.ndim != 2 or w2.shape[1] != m or e.shape != (len(w2), m, m)
            or valid.shape != w2.shape or np.iscomplexobj(w2) or not np.isfinite(w2).all()
            or np.any(w2[valid] <= 0) or not np.isfinite(e).all()
            or not np.allclose(e.conj().swapaxes(-1, -2) @ e, np.eye(m), atol=1e-8, rtol=0)):
        raise ValueError("Inconsistent phonon modes")
    scale = np.zeros_like(w2, float)
    scale[valid] = 1/np.sqrt(2*np.sqrt(w2[valid]))
    return e * inv[None, :, None] * scale[:, None, :]


def project_modes(second, masses, omega2, eigenvectors, valid):
    """Contract both Cartesian indices with zero-point displacements, including 1/2."""
    z = _zero_point(masses, omega2, eigenvectors, valid)
    return _contract(second, z)


def _contract(second, z, *, inplace=False):
    n, m, _ = z.shape
    if second.shape[:4] != (n, n, m, m):
        raise ValueError("Inconsistent two-phonon Cartesian blocks")
    # Both displacement phases are positive, including for degenerate complex modes.
    # A pair has no dependency on other pairs. Reuse projected storage in the
    # direct path and preserve the Cartesian tensor for the full electronic API.
    out = second if inplace else np.empty(second.shape, dtype=np.result_type(second, z))
    for i, j in np.ndindex(n, n):
        out[i, j] = np.einsum("ia,jb,ij...->ab...", z[i], z[j], second[i, j], optimize=True)
        out[i, j] *= .5
    return out


def calculate(ground, responses, **options):
    """Return two-phonon matrices for all ordered q pairs in the order of responses.

    Pass one dfpt.run.calculate dictionary per phonon momentum. The returned
    g2_Ry[q,q',nu,nu',...,k,m,n] transfers q+q' and vanishes on excluded modes.
    """
    # Keep phonon modes and provenance, never the first-order electronic tensors.
    keys = ("q", "k", "k_weights", "band_energy_Ry", "lattice_bohr", "positions_bohr", "masses_u",
            "functional", "exx_alpha", "nspin", "k_plus_q", "eigenvectors", "omega2_au", "valid_mode")
    data = [{key: d[key] for key in keys if key in d} for d in responses]
    fd = FiniteDisplacements(ground, [d["q"] for d in data], **options)
    g = ground
    for i, d in enumerate(data):
        fd.check_response(i, d)
    e = np.stack([d["eigenvectors"] for d in data])
    w2 = np.stack([d["omega2_au"] for d in data])
    valid = np.stack([d["valid_mode"] for d in data])
    z = _zero_point(g.masses, w2, e, valid)
    second, first = fd.cartesian()
    g2 = _contract(second, z)
    return dict(q=fd.q, k=g.k, k_weights=g.weights, k_plus_q_qp=fd.partner[fd.plus],
                nspin=g.nspin, functional=g.functional, exx_alpha=g.alpha,
                band_energy_Ry=g.e, masses_u=g.masses, lattice_bohr=g.lattice,
                positions_bohr=g.sites, eigenvectors=e, omega2_au=w2, valid_mode=valid,
                D2_Ry_per_bohr2=second, D_fd_Ry_per_bohr=first, g2_Ry=g2,
                supercell=fd.repeat, step_bohr=fd.step, scf_count=fd.scf_count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scf", type=Path, help="Full-band SCF NPZ")
    parser.add_argument("responses", type=Path, nargs="+", help="First-order DFPT NPZs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step", type=float, default=DEFAULT_STEP, help="Displacement in Bohr")
    parser.add_argument("--scf-tol", type=float, default=1e-11)
    parser.add_argument("--max-cells", type=int, default=64)
    parser.add_argument("--libxc")
    add_low_rank_argument(parser, forces=False)
    args = parser.parse_args()
    with np.load(args.scf, allow_pickle=False) as state:
        ground = GroundState.from_scf(state, args.libxc, low_rank_exchange=args.low_rank_exchange)

    def responses():
        for path in args.responses:
            with np.load(path, allow_pickle=False) as data:
                yield data

    result = calculate(ground, responses(), step=args.step, scf_tol=args.scf_tol, max_cells=args.max_cells)
    save_result(args.output, result)
    print(f"Wrote {args.output} using {result['scf_count']} supercell SCFs")


if __name__ == "__main__":
    main()
