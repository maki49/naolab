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
from linalg.parallel import get_comm, root_call
from periodic.images import image_phases
from periodic.mesh import k_partners
from ri.options import add_low_rank_argument
from dft import run_scf
from .displacement_cache import DisplacementCache
from .displacements import DisplacementPlan
from .ground import GroundState
from .phonons import Supercell, inverse_sqrt_mass
from .pulay import FoldedFrame, GeometryCorrection, cross_overlap


VERTICES = ("fixed", "transport", "corrected")
DEFAULT_PULAY_STEP = .001
DEFAULT_STEP = .02 * angstrom / physical_constants["Bohr radius"][0]


def _rows(x):
    return "".join(" ".join(map(str, row))+"\n" for row in x)


class FiniteDisplacements:
    """SCF in a diagonal supercell, in the equilibrium KS gauge.

    q is the complete Gamma-centred phonon mesh in any order. The electronic
    mesh may be finer. step is a Cartesian displacement in Bohr.
    symmetry reuses signed Cartesian stencils. symmetry_directions includes
    that reduction and spans the Hessian with rotated Cartesian derivatives.
    scf_symmetry finds the residual space group of each actual supercell.
    cache_dir checkpoints each representative's signed sums in the KS basis.
    vertex="fixed" uses fixed endpoints. "transport" aligns the complete
    moving eigensystem. "corrected" reuses fixed caches and differentiates
    the endpoint correction with pulay_step (Bohr) and DFPT local fields.
    """

    def __init__(self, ground, q, *, step=DEFAULT_STEP, scf_tol=1e-11, maxiter=100,
                 mixing=.4, max_cells=64, symmetry=False, symmetry_directions=False, scf_symmetry=False,
                 cache_dir=None, vertex="fixed", pulay_step=DEFAULT_PULAY_STEP):
        self.g = g = ground
        if vertex not in VERTICES:
            raise ValueError(f"Expected vertex in {VERTICES}")
        if vertex != "fixed" and (g.nspin != 1 or getattr(g, "metallic", False)):
            raise ValueError("Second-order Pulay vertices require an insulating nspin=1 ground state")
        if not 0 < pulay_step < np.inf:
            raise ValueError("Expected positive finite pulay_step in Bohr")
        self.vertex, self.pulay_step = vertex, pulay_step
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
        self.plan = DisplacementPlan(self.sc, q, self.partner, symmetry, directions=symmetry_directions)
        self.frame = FoldedFrame(self.sc, self.partner) if vertex == "transport" else None
        self.cells = self.sc.cells
        self.phase = np.exp(2j*np.pi*(q @ self.cells.T))
        self.correction = (GeometryCorrection(self.sc, self.partner, self.phase)
                           if vertex == "corrected" else None)
        self.sites = self.sc.sites.reshape(n, -1, 3)
        self.step = float(step)
        if scf_symmetry and g.nspin != 1:
            raise ValueError("Displaced SCF symmetry requires nspin=1")
        self.scf_symmetry = scf_symmetry
        self.scf_kpoints = []
        self.scf_exchange_blocks = []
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
        controls = dict(basis_type="lcao", dft_functional=g.functional, nspin=g.nspin,
                        symmetry=1 if scf_symmetry else -1,
                        smearing_method="fixed", nbands=max(g.counts)*n, ecutrho=g.cutoff,
                        pseudo_rcut=g.rcut, scf_thr=scf_tol, scf_nmax=maxiter, mixing_beta=mixing)
        if self.frame is not None:
            controls["nbands"] = g.c.shape[-1]*n
        controls.update(zip(("nx", "ny", "nz"), rep*g.mesh))
        if g.functional == "pbe0":
            controls["exx_fock_alpha"] = g.alpha
            if scf_symmetry and g.alpha and g.low_rank_exchange != "all":
                controls["exx_symmetry_realspace"] = 1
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
        if g.alpha or self.frame is not None:
            nao = len(g.ints.atoms)
            self.ao_order = np.argsort(np.concatenate([cell*nao+np.flatnonzero(g.ints.atoms == a)
                                                       for atoms in self.groups for cell in range(n)
                                                       for a in atoms]))
        self.header = "ATOMIC_SPECIES\n"
        for atoms, path in zip(self.groups, g.upf):
            a = atoms[0]
            self.header += f"{g.symbols[a]} {g.masses[a]} {Path(path).resolve()}\n"
        self.header += "NUMERICAL_ORBITAL\n"+"".join(f"{Path(p).resolve()}\n" for p in g.orbitals)
        if g.alpha and g.auxiliary:
            self.header += "ABFS_ORBITAL\n"+"".join(f"{Path(p).resolve()}\n" for p in g.auxiliary)
        self.header += "LATTICE_CONSTANT\n1.0\nLATTICE_VECTORS\n"+_rows(rep[:, None]*g.lattice)
        self.header += "ATOMIC_POSITIONS\nCartesian\n"
        self.cached_samples = 0
        self.cache = (None if cache_dir is None else
                      DisplacementCache(cache_dir, self.plan, self.step, controls,
                                        transport=self.frame is not None))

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
            # Discover the subgroup of this STRU, including possible supercell
            # translations. Keep the search tolerance below the displacement.
            amplitude = np.max(abs(u))
            tol = min(1.e-6, .01*(amplitude or self.step))
            state = run_scf(case, libxc=g.libxc, initial_density=self.initial,
                            return_potential=self.frame is None,
                            low_rank_exchange=g.low_rank_exchange, symmetry_tol=tol)
        self.scf_count += 1
        if self.scf_symmetry:
            self.scf_kpoints.append(len(state["irreducible_indices"]))
            if "exchange_blocks" in state:
                self.scf_exchange_blocks.append((state["irreducible_exchange_blocks"], state["exchange_blocks"]))
        if not state["converged"]:
            raise RuntimeError(f"Displaced SCF failed at indices {np.argwhere(u).tolist()}, "
                               f"residual {state['residual']:.3g}")
        if g.spinor and np.max(abs(state["magnetization_density"])) > 1e-8:
            raise ValueError("Displacement broke the nonmagnetic spinor condition")
        if self.frame is not None:
            return self.frame.transported(state, (self.sites+u).reshape(-1, 3), self.ao_order), None
        v = state["local_potential_Ry"][:g.nchannels]
        # Interleaved (cell x, grid x, cell y, grid y, cell z, grid z).
        shape = np.column_stack((self.repeat, g.mesh)).ravel()
        local = v.reshape(g.nchannels, *shape).transpose(1, 3, 5, 0, 2, 4, 6).reshape(
            len(self.cells), g.nchannels, -1)
        return local, self._fixed_exchange(state, u) if g.alpha else None

    def _fixed_exchange(self, state, u):
        """Project the displaced AO operator via S(u,u)^-1 S(u,0)."""
        order = self.ao_order
        f = state["exchange_potential_Ry"][:, order][:, :, order]
        if not u.any():
            return f
        s = state["overlap"][:, order][:, :, order]
        # For a stationary ket the mixed overlap equals S(u,u) exactly.
        moved = np.flatnonzero(np.any(u.reshape(-1, 3) != 0, axis=1))
        cols, cross = cross_overlap(self.sc, (self.sites+u).reshape(-1, 3), moved)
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
        """Return the electronic SCF difference in the equilibrium gauge at each transfer.

        u[cell,atom,axis] is real, in Bohr. Includes N to cancel the BvK
        normalization. For transport use the full aligned Hamiltonian.
        For corrected retain the fixed potential here, applying the separate
        geometry step in derivative() after reading the signed SCF sums.
        """
        g = self.g
        u = np.asarray(u)
        if u.shape != self.sites.shape or u.dtype.kind not in "fiu" or not np.isfinite(u).all():
            raise ValueError("Expected real finite displacements [cell,atom,axis]")
        if self._undistorted is None and self.cache is not None:
            self._undistorted = self.cache.load_reference()
        if self._undistorted is None:
            reference = self._potentials(np.zeros_like(self.sites))
            if self.cache is not None:
                self.cache.save_reference(*reference)
            self._undistorted = reference
        local0, fock0 = self._undistorted
        local, fock = self._potentials(u)
        if self.frame is not None:
            return local-local0  # Already in normalized KS transfer blocks.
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
        nc, nat, _ = self.sites.shape
        if not (0 <= cell < nc and 0 <= i < 3*nat and 0 <= j < 3*nat):
            raise IndexError("Cell or Cartesian coordinate out of range")
        return self._evaluate(self.plan.stencil((cell, i, j)))

    @property
    def planned_scf_count(self):
        """Number of supercell solves for one complete Hessian, including equilibrium."""
        return 1 + sum(len(stencil.samples) for stencil in self.plan)

    def populate_cache(self):
        """Finish the electronic representatives without allocating the full Hessian."""
        if self.cache is None:
            raise ValueError("populate_cache requires cache_dir")
        for stencil in self.plan:
            self._signed_sums(stencil, self.step, self.potential_change, self.cache)

    def _evaluate(self, stencil):
        if self.correction is not None:
            self.correction.check_fields()
        second, first = self._differentiate(stencil, self.step, self.potential_change, self.cache)
        if self.correction is not None:
            # Apply after normalization, before symmetry, Fourier and mode projection.
            # Keep the signed sums in the original fixed cache unchanged.
            d2, d1 = self._differentiate(stencil, self.pulay_step, self.correction.change, None)
            second += d2
            if first is not None:
                first += d1
        return second, first

    def _differentiate(self, stencil, step, change, cache):
        second, first = self._signed_sums(stencil, step, change, cache)
        if first is not None:
            return second/step**2, first/(2*step)
        return second/(4*step**2), None

    def _signed_sums(self, stencil, h, change, cache):
        """Accumulate all signs for one independent Cartesian derivative."""
        cell, i, j = stencil.pair
        diagonal = cell == 0 and i == j
        done, second, first = 0, None, None
        if cache is not None:
            saved = cache.load_group(stencil)
            if saved is not None:
                done, second, first = saved
                self.cached_samples += done
        for (s, t), images in stencil.samples[done:]:
            u = np.zeros_like(self.sites)
            flat = u.reshape(len(self.cells), -1)
            flat[cell, i] = s*h
            if not diagonal:
                flat[0, j] = t*h
            value = change(u)
            if second is None:
                second = np.zeros_like(value)
                if diagonal:
                    first = np.zeros_like(value)
            for (a, b), move in images.items():
                block = self.plan.rotate(value, move)
                second += (a*b)*block
                if diagonal:
                    first += a*block
            # Publish only after a converged SCF and all its symmetry images.
            # Keep sums unscaled so a restart uses the same arithmetic order.
            done += 1
            if cache is not None:
                cache.save_group(stencil, done, second, first)
        return second, first

    def check_response(self, i, d):
        """Validate each response and retain its optional local field for post-correction."""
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

        if self.correction is not None and "field_Ry_per_bohr" in d:
            if not np.array_equal(d.get("fft_mesh"), g.mesh):
                raise ValueError("Inconsistent FFT mesh for Pulay correction")
            self.correction.set_field(i, d["field_Ry_per_bohr"])

    def cartesian(self):
        """Return D2[q,q',i,j,...] and D_fd[q,i,...] in Ry/Bohr² and Ry/Bohr."""
        n, m = len(self.q), 3*len(self.g.sites)
        tail = (*self.g.e.shape, self.g.e.shape[-1])
        first = np.zeros((n, m, *tail), complex)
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
        if self.correction is not None:
            self.correction.check_fields()
        n, m = len(self.q), 3*len(self.g.sites)
        second = np.zeros((n, n, m, m, *tail), complex)
        for stencil in self.plan:
            d2, d1 = self._evaluate(stencil)
            for move, outputs, linear in stencil.images:
                if first is not None and linear:
                    rotated = self.plan.rotate(d1, move)
                    for i, weight in linear:
                        first[:, i] += weight*rotated
                block = self.plan.rotate(d2, move)
                if project is not None:
                    block = np.stack([project(t, v) for t, v in zip(self.q, block)])
                    if block.shape != (n, *tail):
                        raise ValueError("Inconsistent projected derivative shape")
                for r, i, j, weight in outputs:
                    # Exchange (R,i,j) with (-R,j,i) and translate back to cell zero.
                    if i == j and r == self.plan.reverse[r]:
                        weight *= .5
                    for a in range(n):
                        term = (weight*self.phase[a, r])*block[self.plus[a]]
                        second[a, :, i, j] += term
                        second[:, a, j, i] += term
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


def _prepare(ground, responses, options):
    # Keep phonon modes and provenance, never the first-order electronic tensors.
    keys = ("q", "k", "k_weights", "band_energy_Ry", "lattice_bohr", "positions_bohr", "masses_u",
            "functional", "exx_alpha", "nspin", "k_plus_q", "eigenvectors", "omega2_au", "valid_mode")
    if options.get("vertex") == "corrected":
        keys += ("field_Ry_per_bohr", "fft_mesh")
    data = [{key: d[key] for key in keys if key in d} for d in responses]
    fd = FiniteDisplacements(ground, [d["q"] for d in data], **options)
    for i, d in enumerate(data):
        fd.check_response(i, d)
    return fd, data


def calculate(ground, responses, **options):
    """Return two-phonon matrices for all ordered q pairs in the order of responses.

    Pass one dfpt.run.calculate dictionary per phonon momentum. The returned
    g2_Ry[q,q',nu,nu',...,k,m,n] transfers q+q' and vanishes on excluded modes.
    """
    fd, data = _prepare(ground, responses, options)
    g = ground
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
                vertex=fd.vertex, pulay_step_bohr=fd.pulay_step if fd.correction is not None else 0.,
                D2_Ry_per_bohr2=second, D_fd_Ry_per_bohr=first, g2_Ry=g2,
                supercell=fd.repeat, step_bohr=fd.step, scf_count=fd.scf_count, cached_samples=fd.cached_samples,
                symmetry=bool(fd.plan.ops), symmetry_directions=fd.plan.directions,
                scf_symmetry=fd.scf_symmetry, scf_kpoints=np.array(fd.scf_kpoints, int),
                scf_exchange_blocks=np.array(fd.scf_exchange_blocks, int).reshape(-1, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scf", type=Path, help="Full-band SCF NPZ")
    parser.add_argument("responses", type=Path, nargs="+", help="First-order DFPT NPZs")
    parser.add_argument("--output", type=Path, help="Write full Cartesian and mode electronic tensors")
    parser.add_argument("--cache-dir", type=Path,
                        help="Resume electronic displacement groups here. Omit --output to only fill the cache")
    parser.add_argument("--step", type=float, default=DEFAULT_STEP, help="Displacement in Bohr")
    parser.add_argument("--vertex", choices=VERTICES, default="fixed",
                        help="Fixed endpoints, polar transport, or a corrected fixed cache (needs DFPT fields)")
    parser.add_argument("--pulay-step", type=float, default=DEFAULT_PULAY_STEP,
                        help="Geometry-only correction step in Bohr")
    parser.add_argument("--scf-tol", type=float, default=1e-11)
    parser.add_argument("--scf-nmax", type=int, default=100, help="Maximum iterations per displaced SCF")
    parser.add_argument("--max-cells", type=int, default=64)
    parser.add_argument("--symmetry", action="store_true", help="Reuse symmetry-equivalent scalar displacements")
    parser.add_argument("--symmetry-directions", action="store_true",
                        help="Also span Cartesian derivative pairs with rotated directions")
    parser.add_argument("--scf-symmetry", action="store_true",
                        help="Reduce k points and native exchange blocks within each scalar supercell SCF")
    parser.add_argument("--libxc")
    add_low_rank_argument(parser, forces=False)
    args = parser.parse_args()
    if args.output is None and args.cache_dir is None:
        parser.error("provide --output or --cache-dir")
    with np.load(args.scf, allow_pickle=False) as state:
        ground = GroundState.from_scf(state, args.libxc, low_rank_exchange=args.low_rank_exchange)

    def responses():
        for path in args.responses:
            with np.load(path, allow_pickle=False) as data:
                yield data

    options = dict(step=args.step, scf_tol=args.scf_tol, maxiter=args.scf_nmax,
                   max_cells=args.max_cells, symmetry=args.symmetry,
                   symmetry_directions=args.symmetry_directions, scf_symmetry=args.scf_symmetry,
                   cache_dir=args.cache_dir, vertex=args.vertex, pulay_step=args.pulay_step)
    comm = get_comm()
    if args.output is None:
        fd, _ = _prepare(ground, responses(), options)
        fd.populate_cache()
        if not comm.rank:
            print(f"Filled {fd.cache.path} using {fd.scf_count} supercell SCFs, "
                  f"reused {fd.cached_samples} displaced samples")
        return
    result = calculate(ground, responses(), **options)
    root_call(comm, lambda: save_result(args.output, result))
    if not comm.rank:
        print(f"Wrote {args.output} using {result['scf_count']} supercell SCFs, "
              f"reused {result['cached_samples']} displaced samples")


if __name__ == "__main__":
    main()
