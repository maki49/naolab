"""Scalar or two-component G0W0 and static BSE on a full Gamma-centred mesh.

All energies and Coulomb matrices here are in Hartree. A pair index is
(hole k, occupied band, empty band), with the electron at k + Q.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from operator import index
from tempfile import TemporaryDirectory

import numpy as np

from abacus_io.scf import SCFBands
from linalg.parallel import get_comm, root_call
from periodic.mesh import bvk_mesh, k_partners
from ri.products import translated_halves
from lr.periodic_exchange import spencer_integrals


def _optional_mbpt():
    try:
        import pylri.mbpt as mbpt
    except ModuleNotFoundError as exc:
        if exc.name not in ("pylri", "pylri.mbpt"):
            raise
        return None
    return mbpt


@contextmanager
def _local_inputs(comm):
    """Propagate a rank-local RI error before entering the next collective."""
    if comm.size == 1:
        yield
        return
    error = None
    try:
        yield
    except Exception as exc:
        error = f"rank {comm.rank}: {type(exc).__name__}: {exc}"
    for message in comm.allgather(error):
        if message is not None:
            raise ValueError(message)


def _sum_rows(comm, array):
    if comm.size > 1:
        from mpi4py import MPI
        comm.Allreduce(MPI.IN_PLACE, array)


def _slices(counts):
    offsets = np.cumsum([0, *counts])
    return [slice(i, j) for i, j in zip(offsets[:-1], offsets[1:])]


def _hermitian(matrix, name):
    adjoint = matrix.swapaxes(-1, -2).conj()
    if not np.allclose(matrix, adjoint, atol=1e-9, rtol=1e-9):
        raise ValueError(f"{name} is not Hermitian")
    return (matrix + adjoint)/2


@dataclass(frozen=True)
class Excitations:
    q: np.ndarray
    backend: str
    energies: np.ndarray
    x: np.ndarray
    y: np.ndarray
    residuals: np.ndarray
    spin: str = "singlet"
    solver: str = "numpy"
    interpolated: bool = False
    gaps_ry: np.ndarray | None = None


class _BSECache:
    """Keep one screening source and at most the current pair of Q sectors."""

    def __init__(self, mesh, source, native, distributed):
        self.mesh, self.source, self.native = mesh, source, native
        self.distributed = distributed
        self.sectors = {}

    def kernels(self, iq, imq, q, components, *, root_only, local):
        if iq not in self.sectors and imq not in self.sectors:
            self.sectors.clear()
        # Keep local BLACS tiles when available. Legacy bindings gather
        # on rank zero and record the completed calls on all other ranks.
        values = self.sectors.setdefault(iq, {})
        missing = tuple(need and i not in values for i, need in enumerate(components))
        if any(missing):
            kwargs = {"local": True} if self.distributed else {}
            if root_only and not self.distributed:
                kwargs["root_only"] = True
            blocks = self.native.kernels(q, components=missing, **kwargs)
            for i, block in enumerate(blocks):
                if block is not None:
                    block.flags.writeable = False
                if missing[i]:
                    values[i] = block
        if self.distributed and not local:
            return tuple(self.native.gather(values[i]) if need else None
                         for i, need in enumerate(components))
        return tuple(values.get(i) for i in range(4))


class GWScreening:
    """One KS starting point, its localized RI integrals and static screening.

    Pass a converged dft.run_scf result and optionally the (Cs, Vs) block
    dictionaries for the same BvK cell. The default uses pyabacus HF/Spencer.
    MPI calls are collective on COMM_WORLD. Rank r keeps atom rows i with
    i % size == r, including when full integral dictionaries are supplied.
    """

    def __init__(self, state, *, integrals=None, lcao_ecut=60., auxiliary_files=(),
                 nfreq=16, minimax_emax=-1.):
        comm = self.comm = get_comm()
        self._bse = None
        self.nfreq = nfreq
        self.minimax_emax = minimax_emax
        g = self.g = SCFBands(state)
        if g.nspin not in (1, 4) or not g.no:
            raise ValueError("GW/BSE requires a closed-shell or spinor insulator")
        self.spinor = g.nspin == 4
        self.mesh = bvk_mesh(g.k, g.weights)
        self.nk, self.nb = g.e.shape
        self.no = g.no
        self.nv = self.nb - self.no
        self.e = g.e/2
        self.vxc = np.asarray(state["vxc_Ry"])/2 if "vxc_Ry" in state else None
        self.partners = np.array([k_partners(g.k, g.weights, q) for q in g.k])
        self.gamma = int(np.argmin(np.linalg.norm(g.k-np.rint(g.k), axis=1)))
        # transfer[k,l] indexes q = k_l - k_k, independent of input ordering.
        self.transfer = np.argsort(self.partners.T, axis=1)

        nat = len(g.sites)
        rows = range(comm.rank, nat, comm.size)
        self.ri_options = None
        if comm.size > 1 and len(set(comm.allgather(integrals is None))) != 1:
            raise ValueError("All ranks must agree on whether to fit or supply RI integrals")
        with _local_inputs(comm):
            if integrals is None:
                self.ri_options = dict(kernel="hf", singularity_correction="spencer", lcao_ecut=lcao_ecut,
                                       auxiliary_files=auxiliary_files)
                # Empty ranks participate in table construction and release.
                integrals = spencer_integrals(g, self.mesh, rows, self.ri_options, comm=comm)
            elif comm.size > 1:
                integrals = tuple({key: v for key, v in blocks.items() if key[0] in rows}
                                  for blocks in integrals)
            self.cs, self.vs = integrals
            try:
                dims = {i: self.cs[i, i, (0, 0, 0)].shape for i in rows}
            except KeyError as exc:
                raise ValueError("Expected an on-site C block for every atom") from exc
        if comm.size > 1:
            dims = {i: shape for part in comm.allgather(dims) for i, shape in part.items()}
        ao = [dims[i][1] for i in range(nat)]
        aux = [dims[i][0] for i in range(nat)]
        if sum(ao) != g.c.shape[-2]:
            raise ValueError("RI and SCF orbital counts differ")
        self.ao, self.aux = _slices(ao), _slices(aux)
        self.naux = sum(aux)
        reciprocal = 2*np.pi*np.linalg.inv(g.lattice).T
        self.data = dict(ao=ao, aux=aux, mesh=self.mesh, energies=self.e, nocc=self.no,
                         partitioned=comm.size > 1,
                         lattice=g.lattice, reciprocal=reciprocal, kcart=g.k @ reciprocal,
                         sites=g.sites, species=g.species, wfc=g.c.swapaxes(-2, -1))
        v = np.zeros((self.nk, self.naux, self.naux), complex)
        with _local_inputs(comm):
            for (i, j, _), block in self.cs.items():
                if (not (0 <= i < nat and 0 <= j < nat) or block.shape != (aux[i], ao[i], ao[j])
                        or np.iscomplexobj(block) or not np.isfinite(block).all()):
                    raise ValueError("Expected real C blocks with axes (aux_i, ao_i, ao_j)")
            for (i, j, r), block in self.vs.items():
                if (not (0 <= i < nat and 0 <= j < nat) or block.shape != (aux[i], aux[j])
                        or np.iscomplexobj(block) or not np.isfinite(block).all()):
                    raise ValueError("Inconsistent V block size")
                v[:, self.aux[i], self.aux[j]] += self._phase(r)[:, None, None]*block
        nblocks = comm.allreduce(len(self.vs)) if comm.size > 1 else len(self.vs)
        if not nblocks:
            raise ValueError("Missing Coulomb blocks")
        _sum_rows(comm, v)
        self.vq = _hermitian(v, "V(q)")

    def _phase(self, r):
        return np.exp(2j*np.pi*(self.g.k @ r))

    @cached_property
    def dataset(self):
        """One native snapshot per model, or None for legacy bindings."""
        mbpt = _optional_mbpt()
        if self.spinor and not getattr(mbpt, "spinor_gw", False):
            return None
        if self.comm.size > 1 and not getattr(mbpt, "mpi", False):
            raise RuntimeError("Rebuild pylri with MPI-capable GW/BSE bindings")
        if hasattr(mbpt, "Dataset"):
            return mbpt.Dataset(self.data, self.cs, self.vq)
        return None

    def g0w0(self, nfreq=None, *, minimax_emax=None):
        """Return diagonal GW results. Grid overrides apply only to this GW call."""
        from pylri import mbpt

        if self.spinor and not getattr(mbpt, "spinor_gw", False):
            raise RuntimeError("Rebuild pylri with two-component LibRPA bindings for spinor GW")
        if self.vxc is None or self.vxc.shape != self.e.shape or not np.isfinite(self.vxc).all():
            raise ValueError("GW needs vxc_Ry from run_scf(..., project_vxc=True)")
        nfreq = self.nfreq if nfreq is None else nfreq
        emax = self.minimax_emax if minimax_emax is None else minimax_emax
        if self.dataset is not None:
            result = self.dataset.g0w0(self.vxc, nfreq, emax)
        else:
            result = mbpt.g0w0(self.data, self.cs, self.vq, self.vxc, nfreq, emax)
        if not all(np.isfinite(a).all() for a in result.values()):
            raise RuntimeError("LibRPA failed to find finite quasiparticle energies or self-energies")
        return result

    @cached_property
    def products(self):
        """B[k,l,m,n,P] expands psi(m,k)* psi(n,l) on the auxiliary basis."""
        b = np.zeros((self.nk, self.nk, self.nb, self.nb, self.naux), complex)
        # Transform the translated ket first, then add the second RI centre
        # by swapping the two Bloch states and conjugating.
        # Trace spin within each density vertex before contracting two vertices.
        coeff = self.g.c if self.spinor else self.g.c[:, None]
        for i, half in translated_halves(self.g.k, self.ao, coeff, self.cs):
            left = coeff[:, :, self.ao[i]].conj()
            b[..., self.aux[i]] = np.einsum("ksim,lsPin->klmnP", left, half, optimize=True)
        _sum_rows(self.comm, b)
        return b + b.transpose(1, 0, 3, 2, 4).conj()

    @cached_property
    def chi0(self):
        """Static Adler–Wiser sum, with both transition directions and spin."""
        chi = np.zeros_like(self.vq)
        for q, partners in enumerate(self.partners):
            for k, l in enumerate(partners):
                f = self.g.occ[k, :, None] - self.g.occ[l, None, :]
                de = self.e[k, :, None] - self.e[l, None, :]
                keep = f != 0
                b = self.products[k, l][keep]
                chi[q] += (b.T*(f[keep]/de[keep])) @ b.conj()/self.nk
        return _hermitian(chi, "chi0")

    @cached_property
    def dense_wq(self):
        """Adler-Wiser reference for static W using dense pair products."""
        dielectric = np.eye(self.naux) - self.vq @ self.chi0
        return _hermitian(np.linalg.solve(dielectric, self.vq), "W(q)")

    @cached_property
    def _screening(self):
        """Static W(q,0) partitioned over contiguous auxiliary rows."""
        return self.dataset.static_screening(self.nfreq, self.minimax_emax)

    @cached_property
    def wq(self):
        """Full W(q,0) in Ha. Use the dense reference with older or absent bindings."""
        if "_screening" in vars(self):
            # Diagnostics must not trigger another response calculation.
            w = self._screening.dense()
            if self._bse is not None and self._bse.source is self._screening:
                self._bse.source = w
            del self._screening
            return w
        mbpt = _optional_mbpt()
        if not hasattr(mbpt, "static_wq") or (self.spinor and not getattr(mbpt, "spinor_gw", False)):
            return self.dense_wq
        if self.dataset is not None:
            w = self.dataset.static_wq(self.nfreq, self.minimax_emax)
        else:
            w = mbpt.static_wq(self.data, self.cs, self.vq, self.nfreq, self.minimax_emax)
        return _hermitian(w, "LibRPA W(q,0)")

    def real_space(self, matrices, *, local=False):
        """Return W(R) blocks, optionally only the rows owned by this rank."""
        blocks = {}
        rows = range(len(self.aux))
        if local:
            rows = rows[self.comm.rank::self.comm.size]
        for r in np.ndindex(*self.mesh):
            phase = self._phase(r).conj()/self.nk
            for i in rows:
                wr = np.einsum("q,qij->ij", phase, matrices[:, self.aux[i]])
                for j, b in enumerate(self.aux):
                    blocks[i, j, r] = wr[:, b]
        return blocks

    def clear_bse_cache(self):
        """Collectively release the prepared interactions, shared RI windows and kernels."""
        if self._bse is not None and hasattr(self._bse.native, "close"):
            self._bse.native.close()
        self._bse = None

    @property
    def native_kernels(self):
        """Cached vertical LibBSE kernels."""
        return self.libbse_kernels((0, 0, 0))

    def libbse_kernels(self, q, *, screened=None):
        """Native kernels at fractional Q. Optionally interpolate (mesh, W(R)) in Ha."""
        iq = self._momentum(q)
        blocks = self._libbse_kernels(iq, screened, (True, True, True, True))
        if self._bse is not None:
            if self.comm.size > 1:
                blocks = root_call(self.comm, lambda: blocks, buffers=True)
            for block in blocks:
                block.flags.writeable = False
        return blocks

    def _libbse_kernels(self, iq, screened, components, *, local=False):
        mbpt = _optional_mbpt()
        if not hasattr(mbpt, "bse_kernels"):
            raise RuntimeError("Rebuild pylri with PYLRI_BSE=ON for the LibBSE kernels")
        if self.spinor and not getattr(mbpt, "spinor_bse", False):
            raise RuntimeError("Rebuild pylri with a LibBSE checkout supporting spinor kernels")
        if hasattr(self.dataset, "prepare_bse"):
            shared_input = getattr(mbpt, "shared_bse_input", False)
            # Respect a previously materialized (possibly edited) W(q) and
            # explicit coarse-grid blocks. The default needs neither.
            distributed_w = screened is None and shared_input and "wq" not in vars(self)
            if screened is None:
                mesh, source = None, self._screening if distributed_w else self.wq
            else:
                mesh, source = tuple(screened[0]), screened[1]
            cache = self._bse
            rebuild = cache is None or cache.mesh != mesh or cache.source is not source
            # Object identity is rank-local. All ranks must make the same
            # decision before entering a collective native initialization.
            if self.comm.size > 1:
                rebuild = self.comm.allreduce(int(rebuild))
            if rebuild:
                kwargs = {"vq": self.vq} if shared_input else {}
                blocks = source
                if screened is None and not distributed_w:
                    blocks = self.real_space(source, local=self.comm.size > 1)
                    if self.comm.size > 1:
                        kwargs["partitioned_w"] = True
                native = self.dataset.prepare_bse(self.vs, blocks, w_mesh=mesh, **kwargs)
                self.clear_bse_cache()
                self._bse = cache = _BSECache(mesh, source, native,
                                              getattr(mbpt, "distributed_bse", False))
            return cache.kernels(iq, self.transfer[iq, self.gamma], self.g.k[iq], components,
                                 root_only=self.comm.size > 1, local=local)
        if getattr(mbpt, "finite_q", False):
            mesh, blocks = (None, self.real_space(self.wq)) if screened is None else screened
            if self.dataset is not None:
                return self.dataset.bse_kernels(self.vs, blocks, q=self.g.k[iq], w_mesh=mesh)
            return mbpt.bse_kernels(self.data, self.cs, self.vs, blocks, q=self.g.k[iq], w_mesh=mesh)
        if screened is not None:
            raise RuntimeError("Coarse W requires the finite-Q LibBSE binding")
        if iq != self.gamma:
            raise RuntimeError("This LibBSE build lacks finite-Q kernels")
        # Upstream LibBSE always opens a per-rank diagnostic log.
        with TemporaryDirectory() as log:
            blocks = self.real_space(self.wq)
            if self.dataset is not None:
                return self.dataset.bse_kernels(self.vs, blocks, log)
            return mbpt.bse_kernels(self.data, self.cs, self.vs, blocks, log)

    def _momentum(self, q):
        q = np.asarray(q, float)
        if q.shape != (3,) or not np.isfinite(q).all():
            raise ValueError("Expected three finite fractional coordinates for Q")
        return int(k_partners(self.g.k, self.g.weights, q)[self.gamma])

    def dense_kernels(self, q):
        """Resonant A(Q) and coupling B(Q,-Q) from Bloch pair products."""
        iq = self._momentum(q)
        plus = self.partners[iq]
        minus = np.argsort(plus)
        v, c = slice(None, self.no), slice(self.no, None)
        b = self.products
        rows = np.arange(self.nk)
        p = b[rows, plus, v, c].reshape(-1, self.naux)
        m = b[rows, minus, v, c].reshape(-1, self.naux)
        x = p.conj() @ self.vq[iq]
        xa, xb = x @ p.T, x @ m.conj().T
        shape = (self.nk, self.no, self.nv)*2
        da, db = np.empty(shape, complex), np.empty(shape, complex)
        for k, a in enumerate(plus):
            for l, d in enumerate(plus):
                w = self.wq[self.transfer[k, l]]
                da[k, :, :, l] = np.einsum("ijP,PQ,abQ->iajb", b[k, l, v, v].conj(),
                                           w, b[a, d, c, c], optimize=True)
                w = self.wq[self.transfer[l, a]]
                db[k, :, :, l] = np.einsum("jaP,PQ,ibQ->iajb", b[l, a, v, c].conj(),
                                           w, b[k, minus[l], v, c].conj(), optimize=True)
        return tuple(a.reshape(xa.shape)/self.nk for a in (xa, da, xb, db))

    def solve(self, qp, q=(0, 0, 0), *, spin=None, tda=False, screened=None,
              solver="auto", nstates=None):
        """Solve the static BSE in Hartree, optionally with coarse (mesh, W(R)) blocks."""
        return self.solve_many(qp, [q], spin=spin, tda=tda, screened=screened,
                               solver=solver, nstates=nstates)[0]

    def solve_many(self, qp, momenta, *, spin=None, tda=False, screened=None,
                   solver="auto", nstates=None):
        """Return the lowest states per Q. Auto uses distributed ELPA when available."""
        if solver not in ("auto", "numpy", "elpa"):
            raise ValueError("Choose solver='auto', 'numpy' or 'elpa'")
        dim = self.nk * self.no * self.nv
        count = dim if nstates is None else index(nstates)
        if not 1 <= count <= dim:
            raise ValueError(f"nstates must be in [1, {dim}]")
        qp = np.asarray(qp, float)
        if (qp.shape != self.e.shape or not np.isfinite(qp).all()
                or qp[:, self.no:].min() <= qp[:, :self.no].max()):
            raise ValueError("Expected finite, gapped quasiparticle bands in KS order")
        if spin is None:
            spin = "spinor" if self.spinor else "singlet"
        if self.spinor and spin != "spinor":
            raise ValueError("Two-component bands require spin='spinor'")
        if not self.spinor and spin not in ("singlet", "triplet"):
            raise ValueError("Choose singlet or triplet for scalar bands")
        factor = {"singlet": 2, "triplet": 0, "spinor": 1}[spin]
        requested = [self._momentum(q) for q in momenta]
        pending = set(requested)
        results = {}
        components = (bool(factor), True, bool(factor) and not tda, not tda)
        mbpt = _optional_mbpt()
        can_use_libbse = hasattr(mbpt, "bse_kernels") and (not self.spinor or getattr(mbpt, "spinor_bse", False))
        finite = getattr(mbpt, "finite_q", False)
        distributed = (solver != "numpy" and can_use_libbse and finite
                       and getattr(mbpt, "distributed_bse", False))
        if solver == "elpa" and not distributed:
            raise RuntimeError("ELPA requires a compatible LibBSE build with PYLRI_BSE_ELPA=ON")

        def kernels(idx, native):
            if native:
                return self._libbse_kernels(idx, screened, components, local=distributed)
            return self.dense_kernels(self.g.k[idx])

        def gaps(idx):
            return (qp[self.partners[idx], None, self.no:] - qp[:, :self.no, None]).ravel()

        def matrices(idx, blocks):
            xa, da, xb, db = blocks
            a = np.diag(gaps(idx)) - da
            if factor:
                a += factor*xa
            b = None if tda else (factor*xb - db if factor else -db)
            return _hermitian(a, "BSE A"), b

        for iq in requested:
            if iq not in pending:
                continue
            native = screened is not None or (can_use_libbse and (iq == self.gamma or finite))
            imq = self.transfer[iq, self.gamma]
            blocks = kernels(iq, native)
            opposite = kernels(imq, native) if not tda and imq != iq else None
            indices = [iq]
            if opposite is not None and imq in pending:
                indices.append(imq)

            def diagonalize():
                a, b = matrices(iq, blocks)
                if tda:
                    return _tda(a, count)
                am, bm = (a, b) if opposite is None else matrices(imq, opposite)
                if not np.allclose(b, bm.T, atol=1e-9, rtol=1e-9):
                    raise ValueError("B(Q) != B(-Q).T")
                return _full_bse(a, am, b, both=len(indices) == 2, nstates=count)

            if distributed:
                states = self._bse.native.solve(
                    blocks, blocks if opposite is None else opposite, gaps(iq), gaps(imq),
                    factor=factor, tda=tda, both=len(indices) == 2, nstates=count)
            else:
                states = root_call(self.comm, diagonalize, buffers=True)
            for idx, state in zip(indices, states, strict=True):
                backend = "LibBSE" if native else "dense RI"
                results[idx] = Excitations(self.g.k[idx].copy(), backend, *state, spin=spin,
                                            solver="elpa" if distributed else "numpy",
                                            interpolated=screened is not None, gaps_ry=2*gaps(idx))
                pending.remove(idx)
        return [results[iq] for iq in requested]


def _tda(a, nstates=None):
    energies, x = np.linalg.eigh(a)
    if nstates is not None and nstates < len(a):
        energies, x = energies[:nstates].copy(), x[:, :nstates].copy()
    residuals = np.linalg.norm(a @ x - x*energies, axis=0)
    return [(energies, x, np.zeros_like(x), residuals)]


def _full_bse(a, am, b, *, both, nstates=None):
    """Solve J M z = omega z for stable M via the Hermitian L^H J L."""
    from scipy.linalg import solve_triangular

    n = len(a)
    metric = np.repeat([1., -1.], n)[:, None]
    m = np.block([[a, b], [b.conj().T, am.conj()]])
    try:
        lower = np.linalg.cholesky(m)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Full BSE requires a positive definite stability matrix") from exc
    adjoint = lower.conj().T
    eig, vec = np.linalg.eigh(adjoint @ (metric*lower))
    count = n if nstates is None else nstates
    modes = slice(n-count if both else n, n+count)
    eig, vec = eig[modes], vec[:, modes]
    z = solve_triangular(adjoint, vec*np.sqrt(abs(eig)))
    residuals = np.linalg.norm(metric*(m @ z) - z*eig, axis=0)
    states = [(eig[-count:], z[:n, -count:], z[n:, -count:], residuals[-count:])]
    if both:
        # A negative eigenpair at Q gives a positive one at -Q after
        # swapping and conjugating the two components. No TR degeneracy
        # assumption on the input quasiparticle energies is required.
        neg = slice(count-1, None, -1)
        np.conjugate(z[:, :count], out=z[:, :count])
        states.append((-eig[neg], z[n:, neg], z[:n, neg], residuals[neg]))
    return states


def main():
    import argparse

    from periodic.mesh import reduced_coordinate
    from dft import run_scf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--libxc")
    parser.add_argument("--lcao-ecut", type=float, default=60., help="RI tabulation cutoff in Ry")
    parser.add_argument("--nfreq", type=int, default=16)
    parser.add_argument("--minimax-emax", type=float, default=-1., help="upper fit bound in Hartree")
    parser.add_argument("--spin", choices=("singlet", "triplet", "spinor"),
                        help="default: singlet for scalar bands, spinor for two-component bands")
    parser.add_argument("--tda", action="store_true")
    parser.add_argument("--solver", choices=("auto", "elpa", "numpy"), default="auto")
    parser.add_argument("--nstates", type=int, help="number of lowest excitations to return per Q")
    parser.add_argument("--q", type=reduced_coordinate, nargs=3, action="append", help="repeat for more Q")
    args = parser.parse_args()
    state = run_scf(args.case, libxc=args.libxc, project_vxc=True)
    model = GWScreening(state, lcao_ecut=args.lcao_ecut, nfreq=args.nfreq,
                        minimax_emax=args.minimax_emax)
    gw = model.g0w0()
    ev = 27.211386245988
    if not model.comm.rank:
        print("LibRPA G0W0 quasiparticle energies (eV)\n", gw["qp"]*ev, flush=True)
    momenta = args.q or [(0, 0, 0)]
    for result in model.solve_many(gw["qp"], momenta, spin=args.spin, tda=args.tda,
                                   solver=args.solver, nstates=args.nstates):
        if model.comm.rank:
            continue
        print(f"Q={result.q}  {result.backend}  {result.solver}  {result.spin}  "
              f"{'TDA' if args.tda else 'full BSE'}")
        print("Excitations (eV)", result.energies*ev)
        print(f"Maximum residual {max(result.residuals):.3g} Ha")


if __name__ == "__main__":
    main()
