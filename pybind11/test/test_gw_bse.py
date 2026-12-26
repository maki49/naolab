"""Small-cell integration checks. Run collectively from the repo root."""
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from mpi4py import MPI
import numpy as np

if find_spec("pylri.mbpt") is not None:
    from pylri import mbpt
else:
    mbpt = None

CASE = Path(__file__).resolve().parents[2]/"lr-mbpt/examples/bse_h2"


def variant_model(*, mesh=None, dimer_pair=False, nbands=None):
    """Use the H2 cell for alternate meshes and a four-band H2 pair."""
    from dft import run_scf
    from lr.bse import GWScreening

    with TemporaryDirectory() as tmp:
        case = Path(tmp)
        inputs = (CASE/"INPUT").read_text().replace("../../../tests", str(CASE.parents[2]/"tests"))
        structure = (CASE/"STRU").read_text()
        if dimer_pair:
            inputs = inputs.replace("nbands 2", "nbands 4")
            # Two copies at y = 2 and 6 Bohr, with the original bond length.
            header, sites = structure.rsplit("\n2\n", 1)
            structure = header + "\n4\n" + "".join(
                sites.replace("4.0 4.0", f"{y} 4.0") for y in (2., 6.))
        elif nbands is not None:
            structure = structure.replace("6au_60Ry_1s.orb", "6au_60Ry_2s1p.orb")
            inputs = inputs.replace("nbands 2", f"nbands {nbands}")
        (case/"INPUT").write_text(inputs)
        (case/"STRU").write_text(structure)
        kpt = (CASE/"KPT").read_text() if mesh is None else f"K_POINTS\n0\nGamma\n{mesh} 1 1 0 0 0\n"
        (case/"KPT").write_text(kpt)
        return GWScreening(run_scf(case, libxc=os.getenv("LIBXC"), project_vxc=True))


def pole_self_energy(model, qp):
    """Independent real-frequency RPA poles and W residues for this TR-symmetric cell."""
    sigma = np.zeros_like(qp)
    sign = np.where(np.arange(model.nb) < model.no, 1., -1.)
    # Both transition directions contribute. Spinors count each state once.
    filling = 1 if model.spinor else 2
    for q, partners in enumerate(model.partners):
        de = model.e[partners, None, model.no:] - model.e[:, :model.no, None]
        b = model.products[np.arange(model.nk), partners, :model.no, model.no:]
        f = b.reshape(-1, model.naux).T*np.sqrt(2*filling*de.ravel()/model.nk)
        v = model.vq[q]
        values, u = np.linalg.eigh(np.diag(de.ravel()**2) + f.conj().T @ v @ f)
        omega = np.sqrt(values)
        residues = v @ f @ u/np.sqrt(2*omega)
        static = v - (residues*(2/omega)) @ residues.conj().T
        np.testing.assert_allclose(model.wq[q], static, atol=1e-10, rtol=0.)
        for k, l in enumerate(partners):
            strength = abs(model.products[k, l].conj() @ residues)**2
            denom = qp[k, :, None, None] - model.e[l, None, :, None] + sign[:, None]*omega
            sigma[k] += (strength/denom).sum(axis=(1, 2))/model.nk
    return sigma


def folded_kernels(model):
    """All vertical supercell transitions include each primitive momentum."""
    g = model.g
    nk, no = model.nk, model.no
    nat = len(g.sites)
    cells = np.array(list(np.ndindex(*model.mesh)))
    phases = np.exp(2j*np.pi*(g.k @ cells.T))/np.sqrt(nk)
    # Occupied and empty states are separately sorted by energy in the supercell.
    order = np.argsort(model.e.ravel())
    wfc = np.einsum('kt,kim->kmti', phases, g.c).reshape(nk*model.nb, -1)
    data = dict(partitioned=model.comm.size > 1, ao=model.data['ao']*nk, aux=model.data['aux']*nk, mesh=(1, 1, 1),
                energies=model.e.reshape(-1)[order][None], nocc=nk*no,
                lattice=model.mesh[:, None]*g.lattice,
                reciprocal=model.data['reciprocal']/model.mesh[:, None],
                kcart=np.zeros((1, 3)), species=g.species*nk,
                sites=(g.sites + (cells @ g.lattice)[:, None, :]).reshape(-1, 3),
                wfc=wfc[order][None])

    def expand(blocks):
        out = {}
        for t, cell in enumerate(cells):
            for (i, j, r), block in blocks.items():
                u = np.ravel_multi_index((cell+r) % model.mesh, model.mesh)
                key = (t*nat+i, u*nat+j, (0, 0, 0))
                out[key] = out.get(key, 0) + block
        return out

    with TemporaryDirectory() as log:
        kernels = mbpt.bse_kernels(data, expand(model.cs), expand(model.vs),
                                    expand(model.real_space(model.wq)), log)

    # Reorder (valence, conduction) to (hole k, occupied, empty at k+Q).
    indices = np.argsort(order).reshape(model.e.shape)
    sectors = []
    for row in model.partners:
        i = indices[:, :no, None]
        a = indices[row, None, no:] - nk*no
        sectors.append((i*(nk*model.nv) + a).ravel())
    return kernels, sectors, order


@unittest.skipUnless(mbpt is not None and (MPI.COMM_WORLD.size == 1 or getattr(mbpt, "mpi", False)),
                     "needs LibRPA with the requested MPI support")
class TestGW(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dft import run_scf
        from lr.bse import GWScreening

        cls.state = run_scf(CASE, libxc=os.getenv("LIBXC"), project_vxc=True)
        cls.model = GWScreening(cls.state)
        cls.addClassCleanup(cls.model.clear_bse_cache)
        cls.gw = cls.model.g0w0()

    def test_vxc_and_exchange(self):
        from ao.test.sampled import sample_psi
        from lr.periodic_orbitals import PeriodicOrbitals
        from xc.fields import LocalXC

        state, model = self.state, self.model
        # Project directly on the sampled Bloch functions. The stored SCF
        # density is renormalized after quadrature, unlike each orbital.
        g = PeriodicOrbitals.from_scf(state)
        v = LocalXC(g.spin_density, None, "lda", os.getenv("LIBXC")).v.ravel()
        diag = g.dv*g.domain.sum(np.einsum("kpj,p->kj", abs(sample_psi(g))**2, v))
        np.testing.assert_allclose(diag, state["vxc_Ry"], atol=1e-9, rtol=0.)
        b = model.products[:, :, :, :model.no]
        x = -np.einsum("klijP,klPQ,klijQ->ki", b.conj(), model.vq[model.transfer], b)/model.nk
        np.testing.assert_allclose(self.gw["exx"], x, atol=1e-11, rtol=0.)

    def test_gw_and_screening(self):
        gw = self.gw
        reference = pole_self_energy(self.model, gw["qp"])
        np.testing.assert_allclose(gw["sigc_re"], reference, rtol=0., atol=2e-5)
        eqp = self.model.e - self.model.vxc + gw["exx"] + gw["sigc_re"]
        np.testing.assert_allclose(gw["qp"], eqp, atol=2e-9, rtol=0.)

    def test_static_wq(self):
        from lr.bse import GWScreening

        # A fresh model must be able to screen without the dynamic GW step
        # or the dense Python tensor of band-pair products.
        m = GWScreening(self.state, integrals=(self.model.cs, self.model.vs))
        w = m.wq
        self.assertNotIn("products", vars(m))
        self.assertNotIn("chi0", vars(m))
        self.assertIs(w, m.wq)
        self.assertGreater(abs(w.imag).max(), 1e-3)
        np.testing.assert_allclose(w, m.dense_wq, atol=1e-10, rtol=0.)

        # LibRPA's frequency and q maps have a different traversal order
        # from the input. Move Gamma away from the first slot as well.
        order = [2, 0, 1]
        data = dict(m.data)
        for key in ("kcart", "energies", "wfc"):
            data[key] = data[key][order]
        actual = mbpt.static_wq(data, m.cs, m.vq[order], nfreq=20)
        np.testing.assert_allclose(actual, m.dense_wq[order], atol=1e-10, rtol=0.)

    @unittest.skipUnless(getattr(mbpt, "shared_bse_input", False), "needs shared LibBSE input")
    def test_distributed_screening(self):
        from lr.bse import GWScreening

        m = GWScreening(self.state, integrals=(self.model.cs, self.model.vs))
        self.addCleanup(m.clear_bse_cache)
        sectors = m.g.k[[1, 2, 0]]
        kernels = [m.libbse_kernels(q) for q in sectors]
        self.assertNotIn("wq", vars(m))
        w = m._screening
        intervals = m.comm.allgather((w.first_row, w.local_rows))
        start = 0
        for i, (first, rows) in enumerate(intervals):
            self.assertEqual(first, start)
            self.assertEqual(rows, m.naux // m.comm.size + (i < m.naux % m.comm.size))
            start += rows
        self.assertEqual(start, m.naux)

        direct = m._bse.native
        self.assertEqual(direct.direct_v, direct.shared_w)
        self.assertFalse(direct.shared_v)
        if m.comm.size <= 4:
            self.assertTrue(direct.shared_w)
        # Omit the reciprocal-space lookup to exercise V(R) on the same mesh.
        cells = m.dataset.prepare_bse(m.vs, w)
        self.addCleanup(cells.close)
        self.assertEqual(cells.shared_v, direct.shared_w)
        self.assertFalse(cells.direct_v)
        for q, expected in zip(sectors, kernels):
            np.testing.assert_allclose(cells.kernels(q), expected, atol=1e-11, rtol=0.)
        with self.assertRaisesRegex(ValueError, "original Dataset"):
            self.model.dataset.prepare_bse(m.vs, w)
        # Explicit diagnostics reuse the response and keep the prepared plan.
        np.testing.assert_allclose(m.wq, m.dense_wq, atol=1e-10, rtol=0.)
        self.assertNotIn("_screening", vars(m))
        for q, expected in zip(sectors, kernels):
            np.testing.assert_allclose(expected, m.dense_kernels(q), atol=1e-11, rtol=0.)
            m.libbse_kernels(q)
            self.assertIs(m._bse.native, direct)

    def test_shared_dataset(self):
        m = self.model
        v = m.vq.copy()
        ds = mbpt.Dataset(m.data, m.cs, v)
        v.fill(0)
        np.testing.assert_allclose(ds.static_wq(20), m.dense_wq, atol=1e-10, rtol=0.)
        for nfreq in (16, 14):
            gw = ds.g0w0(m.vxc, nfreq)
            fresh = mbpt.g0w0(m.data, m.cs, m.vq, m.vxc, nfreq)
            for name in gw:
                np.testing.assert_allclose(gw[name], fresh[name], atol=2e-6, rtol=0.)
            np.testing.assert_allclose(ds.static_wq(), m.wq, atol=1e-11, rtol=0.)
            if getattr(mbpt, "finite_q", False):
                q = m.g.k[1]
                kernels = ds.bse_kernels(m.vs, m.real_space(m.wq), q=q)
                np.testing.assert_allclose(kernels, m.dense_kernels(q), atol=1e-11, rtol=0.)
        self.assertIs(m.dataset, m.dataset)
        np.testing.assert_allclose(ds.static_wq(20), m.dense_wq, atol=1e-10, rtol=0.)

    @unittest.skipUnless(MPI.COMM_WORLD.size > 1, "needs multiple ranks")
    def test_mpi_blocks(self):
        from lr.bse import GWScreening

        m, comm = self.model, MPI.COMM_WORLD
        self.assertTrue(m.data["partitioned"])
        with self.assertRaisesRegex(ValueError, "fit or supply"):
            GWScreening(self.state, integrals=(m.cs, m.vs) if comm.rank else None)
        self.assertTrue(all(i % comm.size == comm.rank for i, j, r in m.cs))
        self.assertTrue(all(i % comm.size == comm.rank for i, j, r in m.vs))
        cs, vs = (dict(item for part in comm.allgather(blocks) for item in part.items())
                  for blocks in (m.cs, m.vs))
        full = dict(m.data, partitioned=False)
        ds = mbpt.Dataset(full, cs, m.vq)
        np.testing.assert_allclose(ds.static_wq(), m.dense_wq, atol=1e-10, rtol=0.)
        gw = ds.g0w0(m.vxc)
        for name, value in self.gw.items():
            np.testing.assert_allclose(gw[name], value, atol=2e-6, rtol=0.)
        if getattr(mbpt, "finite_q", False):
            q = m.g.k[1]
            blocks = ds.bse_kernels(vs, m.real_space(m.wq), q=q)
            np.testing.assert_allclose(blocks, m.dense_kernels(q), atol=1e-11, rtol=0.)
            result = m.solve(self.gw["qp"], q)
            if hasattr(mbpt, "BSE"):
                for sector in m._bse.sectors.values():
                    self.assertEqual(len(sector), 4)
                    if result.solver == "elpa":
                        self.assertTrue(all(v.ndim == 1 and not v.flags.writeable
                                            for v in sector.values()))
                    else:
                        self.assertTrue(all((v is None) == bool(comm.rank) for v in sector.values()))
                # If just one rank replaces its dictionary, every rank must
                # still take the same prepare/cache path.
                ws = m.real_space(m.wq)
                trial = m.solve(m.e, q, screened=(m.mesh, ws), tda=True)
                if not comm.rank:
                    ws = ws.copy()
                again = m.solve(m.e, q, screened=(m.mesh, ws), tda=True)
                np.testing.assert_allclose(again.energies, trial.energies, atol=1e-11, rtol=0.)
            for a in (result.energies, result.x, result.y, result.residuals):
                np.testing.assert_array_equal(a, comm.bcast(a, root=0))

        # Corrupt only the owner. Other ranks must not enter a native
        # collective with a partial input after the owner has failed.
        broken = dict(m.cs)
        if comm.rank == 0:
            broken[0, 0, (0, 0, 0)] = np.zeros((1, 1, 0))
        with self.assertRaisesRegex(ValueError, "rank 0"):
            mbpt.Dataset(m.data, broken, m.vq)
        if comm.rank == 0:
            del broken[0, 0, (0, 0, 0)]
        with self.assertRaisesRegex(ValueError, "rank 0"):
            GWScreening(self.state, integrals=(broken, m.vs))

    def test_invalid_inputs(self):
        m = self.model
        with self.assertRaisesRegex(ValueError, "k mesh"):
            m.solve(self.gw["qp"], [.25, 0., 0.])
        with self.assertRaisesRegex(ValueError, "minimax"):
            m.g0w0(7)
        with self.assertRaisesRegex(ValueError, "wfc"):
            mbpt.g0w0(dict(m.data, wfc=m.g.c[:, :, :1]), m.cs, m.vq, m.vxc)
        with self.assertRaisesRegex(ValueError, "minimax"):
            mbpt.static_wq(m.data, m.cs, m.vq, 7)
        with self.assertRaisesRegex(ValueError, "V"):
            mbpt.static_wq(m.data, m.cs, m.vq[:1])
        with self.assertRaisesRegex(ValueError, "scalar"):
            m.solve(m.e, spin="spinor")

    @unittest.skipUnless(getattr(mbpt, "spinor_bse", False), "needs spinor LibBSE")
    def test_spinor_scalar_limit(self):
        """Rotate each doublet independently, including states at opposite momenta."""
        from lr.bse import GWScreening

        m = self.model
        rng = np.random.default_rng(70)
        shape = (*m.e.shape, 2, 2)
        u = np.linalg.qr(rng.normal(size=shape) + 1j*rng.normal(size=shape))[0]
        c = np.einsum("kim,kmsj->ksimj", m.g.c, u).reshape(m.nk, 2, m.g.c.shape[1], 2*m.nb)
        state = dict(self.state, nspin=4, coefficients=c, occupations=m.g.occ.repeat(2, axis=1)/2,
                     eigenvalues_Ry=m.g.e.repeat(2, axis=1), vxc_Ry=self.state["vxc_Ry"].repeat(2, axis=1))
        s = GWScreening(state, integrals=(m.cs, m.vs))
        self.assertEqual(s.no, 2*m.no)
        self.assertEqual(s.data["wfc"].shape, (m.nk, 2, 2*m.nb, m.g.c.shape[1]))
        gw = s.g0w0()
        np.testing.assert_allclose(s.wq, m.wq, atol=1e-10, rtol=0.)
        np.testing.assert_allclose(gw["exx"], self.gw["exx"].repeat(2, axis=1), atol=1e-11, rtol=0.)
        # Eliminate the small independent Padé errors when checking degeneracies.
        qp = self.gw["qp"].repeat(2, axis=1)
        np.testing.assert_allclose(gw["qp"], qp, atol=2e-5, rtol=0.)
        for q in s.g.k:
            np.testing.assert_allclose(s.libbse_kernels(q), s.dense_kernels(q), atol=1e-11, rtol=0.)
        for tda in (True, False):
            states = s.solve_many(qp, s.g.k, tda=tda)
            for q, result in zip(s.g.k, states):
                singlet, triplet = [m.solve(self.gw["qp"], q, spin=ch, tda=tda).energies
                                    for ch in ("singlet", "triplet")]
                ref = np.sort(np.r_[singlet, triplet.repeat(3)])
                self.assertEqual((result.backend, result.spin), ("LibBSE", "spinor"))
                np.testing.assert_allclose(result.energies, ref, atol=1e-11, rtol=0.)
                self.assertLess(result.residuals.max(), 1e-11)

        with self.assertRaisesRegex(ValueError, "spinor"):
            s.solve(qp, spin="singlet")
        with self.assertRaisesRegex(ValueError, "wfc"):
            mbpt.Dataset(dict(s.data, wfc=s.data["wfc"][:, :1]), s.cs, s.vq)
        with self.assertRaisesRegex(ValueError, "integer"):
            GWScreening(dict(state, occupations=2*state["occupations"]))
        with self.assertRaisesRegex(ValueError, "SCF"):
            GWScreening(dict(state, coefficients=c[:, 0]))

        # Legacy extensions must never silently use just the first component.
        with patch("lr.bse._optional_mbpt", return_value=None):
            dense = GWScreening(state, integrals=(m.cs, m.vs))
            for actual, expected in zip(dense.solve_many(qp, s.g.k), states):
                self.assertEqual(actual.backend, "dense RI")
                np.testing.assert_allclose(actual.energies, expected.energies, atol=1e-10, rtol=0.)

    @unittest.skipUnless(getattr(mbpt, "spinor_gw", False), "needs spinor LibRPA")
    def test_soc_si(self):
        """Fully relativistic Si, including spin-orbit entangled valence bands."""
        from dft import run_scf
        from lr.bse import GWScreening
        from lr.excitons import ExcitonSector
        from lr.periodic_orbitals import PeriodicOrbitals
        from ste import carrier_densities

        state = run_scf(CASE.parents[2]/"dft/examples/si-soc", project_vxc=True)
        m = GWScreening(state)
        for blocks in (m.cs, m.vs):
            self.assertTrue(all(i % m.comm.size == m.comm.rank for i, _, _ in blocks))
        self.assertEqual((m.no, m.nv), (8, 8))
        self.assertGreater(m.e[0, 4] - m.e[0, 2], .001)
        gw = m.g0w0()
        np.testing.assert_allclose(m.wq, m.dense_wq, atol=1e-9, rtol=0.)
        b = m.products[0, 0, :, :m.no]
        exx = -np.einsum("ijP,PQ,ijQ->i", b.conj(), m.vq[0], b)
        np.testing.assert_allclose(gw["exx"][0], exx, atol=1e-10, rtol=0.)
        np.testing.assert_allclose(gw["sigc_re"], pole_self_energy(m, gw["qp"]), atol=2e-6, rtol=0.)
        np.testing.assert_allclose(gw["qp"][:, ::2], gw["qp"][:, 1::2], atol=1e-7, rtol=0.)
        if getattr(mbpt, "spinor_bse", False):
            np.testing.assert_allclose(m.native_kernels, m.dense_kernels([0, 0, 0]), atol=1e-11, rtol=0.)
        self.assertLess(m.solve(gw["qp"]).residuals.max(), 1e-11)
        tda = m.solve(gw["qp"], spin="spinor", tda=True)
        g = PeriodicOrbitals.from_scf(state)
        self.assertTrue(np.shares_memory(g.c, state["coefficients"]))
        self.assertTrue(np.shares_memory(g.magnetization_density, state["magnetization_density"]))
        roots = ExcitonSector.from_bse(g, tda, 3)
        np.testing.assert_allclose(roots.energies_ry, 2*tda.energies[:3])
        for rho in carrier_densities([roots], [[1., 0., 0.]], [[0, 0, 0]]):
            self.assertAlmostEqual(g.dv*g.domain.sum(rho.sum()), 1., delta=1e-4)

    def test_single_transition(self):
        m = variant_model(mesh=1)
        np.testing.assert_allclose(m.wq, m.dense_wq, atol=1e-10, rtol=0.)
        gw = m.g0w0()
        np.testing.assert_allclose(gw["sigc_re"], pole_self_energy(m, gw["qp"]), atol=2e-6)
        if hasattr(mbpt, "BSE"):
            # Every non-root BLACS tile is empty for this one transition.
            for tda in (False, True):
                result = m.solve(gw["qp"], tda=tda)
                self.assertLess(result.residuals.max(), 1e-11)
                self.assertEqual(result.x.shape, (1, 1))
                np.testing.assert_allclose(result.energies,
                                           m.solve(gw["qp"], tda=tda, solver="numpy").energies,
                                           atol=1e-11, rtol=0.)

    @unittest.skipUnless(hasattr(mbpt, "BSE"), "needs reusable LibBSE")
    def test_multiband_scan(self):
        m = variant_model(dimer_pair=True)
        self.assertEqual((m.no, m.nv), (2, 2))
        gw = m.g0w0()
        np.testing.assert_allclose(m.wq, m.dense_wq, atol=1e-10, rtol=0.)
        states = m.solve_many(gw["qp"], m.g.k)
        for result in states:
            self.assertEqual(len(result.energies), 12)
            self.assertLess(result.residuals.max(), 1e-11)
            np.testing.assert_allclose(m.libbse_kernels(result.q), m.dense_kernels(result.q),
                                       atol=1e-11, rtol=0.)

    @unittest.skipUnless(hasattr(mbpt, "bse_kernels"), "needs LibBSE")
    def test_momentum_sectors(self):
        model = self.model
        kernels, sectors, _ = folded_kernels(model)
        for iq, q in enumerate(model.g.k):
            dense = model.dense_kernels(q)
            if iq == model.gamma or getattr(mbpt, "finite_q", False):
                native = model.libbse_kernels(q)
                np.testing.assert_allclose(native, dense, atol=1e-11, rtol=0.)
            minus = model._momentum(-q)
            for i, (supercell, actual) in enumerate(zip(kernels, dense)):
                # A conserves Q. B couples the +Q and -Q subspaces.
                target = iq if i < 2 else minus
                for j, columns in enumerate(sectors):
                    block = supercell[np.ix_(sectors[iq], columns)]
                    np.testing.assert_allclose(block, actual if j == target else 0., atol=1e-11, rtol=0.)

    @unittest.skipUnless(hasattr(mbpt, "BSE"), "needs reusable LibBSE")
    def test_prepared_bse(self):
        m = self.model
        # Only the native scan owns the temporary Dataset after this line.
        scan = mbpt.Dataset(m.data, m.cs, m.vq).prepare_bse(m.vs, m.real_space(m.wq))
        with self.assertRaisesRegex(ValueError, "commensurate"):
            scan.kernels([.25, 0, 0])
        for q in m.g.k[::-1]:
            kernels = scan.kernels(q, components=(False, True, False, False))
            self.assertEqual([v is not None for v in kernels], [False, True, False, False])
            np.testing.assert_allclose(kernels[1], m.dense_kernels(q)[1], atol=1e-11, rtol=0.)
            np.testing.assert_allclose(scan.kernels(q), m.dense_kernels(q), atol=1e-11, rtol=0.)

    @unittest.skipUnless(hasattr(mbpt, "BSE"), "needs reusable LibBSE")
    def test_scan_and_partial_kernels(self):
        from lr.bse import GWScreening

        m = GWScreening(self.state, integrals=(self.model.cs, self.model.vs))
        # The spies create reference cycles. MPI_Win_free must run collectively
        # instead of waiting for each interpreter's cyclic garbage collector.
        self.addCleanup(m.clear_bse_cache)
        m.real_space = Mock(wraps=m.real_space)
        ds = m.dataset
        m.dataset = Mock(wraps=ds)
        m.dataset.prepare_bse.side_effect = lambda *a, **kw: Mock(wraps=ds.prepare_bse(*a, **kw))
        zero, plus, minus = m.g.k
        qp = self.gw["qp"].copy()
        qp[1, -1] += .07  # The two signs must come from distinct eigenpairs.
        m.solve(qp, plus, spin="triplet", tda=True)
        calls = m._bse.native.kernels
        self.assertEqual(calls.call_args.kwargs["components"], (False, True, False, False))
        m.solve(qp, plus, tda=True)
        self.assertEqual(calls.call_args.kwargs["components"], (True, False, False, False))
        m.solve(qp, plus)
        self.assertEqual(calls.call_args_list[2].kwargs["components"], (False, False, True, True))
        self.assertEqual(calls.call_count, 4)
        m.solve(qp, minus)
        self.assertEqual(calls.call_count, 4)

        with patch.object(np.linalg, "eigh", wraps=np.linalg.eigh) as eigh:
            states = m.solve_many(qp, [minus, zero, plus, minus + [1, 0, 0]])
            expected = 2 if not m.comm.rank and states[0].solver == "numpy" else 0
            self.assertEqual(eigh.call_count, expected)
        if states[0].solver == "elpa":
            self.assertEqual(m._bse.native.solve.call_count, 6)
            self.assertFalse(m._bse.native.gather.called)
        self.assertIs(states[0], states[-1])
        self.assertGreater(abs(states[0].energies - states[2].energies).max(), .001)
        for state in states:
            ref = m.solve(qp, state.q)
            np.testing.assert_allclose(state.energies, ref.energies, atol=1e-11, rtol=0.)
            overlap = ref.x.conj().T @ state.x - ref.y.conj().T @ state.y
            np.testing.assert_allclose(abs(overlap), np.eye(len(state.x)), atol=1e-10, rtol=0.)
        if getattr(mbpt, "shared_bse_input", False):
            self.assertEqual(m.real_space.call_count, 0)
            self.assertEqual(m.dataset.static_screening.call_count, 1)
            self.assertNotIn("wq", vars(m))
        else:
            self.assertEqual(m.real_space.call_count, 1)
        self.assertEqual(m.dataset.prepare_bse.call_count, 1)
        self.assertLessEqual(len(m._bse.sectors), 2)
        self.assertFalse(m.libbse_kernels(plus)[0].flags.writeable)
        previous = m._bse.native
        m.clear_bse_cache()
        if hasattr(previous, "close"):
            previous.close.assert_called_once_with()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                previous.kernels(plus)
        m.solve(qp, plus)
        self.assertEqual(m.dataset.prepare_bse.call_count, 2)

    def test_solver_selection(self):
        m = self.model
        qp = self.gw["qp"]
        for count in (0, -1, 1 + m.nk*m.no*m.nv):
            with self.assertRaisesRegex(ValueError, "nstates"):
                m.solve(qp, nstates=count)
        with self.assertRaisesRegex(ValueError, "solver"):
            m.solve(qp, solver="missing")
        with patch("lr.bse._optional_mbpt", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "ELPA"):
                m.solve(qp, solver="elpa")

    @unittest.skipUnless(getattr(mbpt, "distributed_bse", False), "needs distributed LibBSE")
    def test_distributed_spectrum(self):
        # Break time-reversal symmetry in the QP energies to test negative
        # columns independently of the positive-frequency branch.
        m = self.model
        qp = self.gw["qp"].copy()
        qp[1, -1] += .07
        qs = m.g.k[[1, 2, 0, 1]]
        for tda in (False, True):
            for spin in ("singlet", "triplet"):
                ref = m.solve_many(qp, qs, spin=spin, tda=tda, solver="numpy")
                with patch("lr.bse.root_call", side_effect=AssertionError("root solve")):
                    actual = m.solve_many(qp, qs, spin=spin, tda=tda, solver="elpa", nstates=2)
                self.assertIs(actual[0], actual[-1])
                self.assertGreater(abs(actual[0].energies-actual[1].energies).max(), .001)
                for state, dense in zip(actual, ref):
                    self.assertEqual(state.solver, "elpa")
                    self.assertEqual(state.x.shape, (3, 2))
                    np.testing.assert_allclose(state.energies, dense.energies[:2], atol=1e-11, rtol=0.)
                    overlap = dense.x.conj().T @ state.x - dense.y.conj().T @ state.y
                    np.testing.assert_allclose(abs(overlap), np.eye(3, 2), atol=1e-10, rtol=0.)
                    self.assertLess(state.residuals.max(), 1e-11)

    @unittest.skipUnless(getattr(mbpt, "distributed_bse", False), "needs distributed LibBSE")
    def test_distributed_block_checks(self):
        m = self.model
        plan = m.dataset.prepare_bse(m.vs, m.real_space(m.wq))
        self.addCleanup(plan.close)
        blocks = plan.kernels(m.g.k[1], local=True)
        opposite = plan.kernels(m.g.k[2], local=True)
        gaps = np.ones(m.nk)

        def solve(direct_b):
            plan.solve(blocks, (*opposite[:3], direct_b), gaps, gaps,
                       factor=2, tda=False, both=True, nstates=1)

        # A single malformed local tile must be reported on every rank
        # before any of them enter a distributed transpose or factorization.
        bad = opposite[3].copy()
        with self.assertRaisesRegex(ValueError, "direct tile"):
            solve(bad[1:] if m.comm.rank == 0 else bad)
        if m.comm.rank == 0:
            bad[0] += .1j
        with self.assertRaisesRegex(ValueError, "B\\(Q\\)"):
            solve(bad)

    @unittest.skipUnless(getattr(mbpt, "distributed_bse", False), "needs distributed LibBSE")
    def test_unequal_band_windows(self):
        # At four ranks a two-point mesh has fewer retained k pairs than
        # ranks. Three points exercise the shared transform at distinct +/-Q.
        for mesh in (2, 3):
            m = variant_model(mesh=mesh, nbands=4)
            self.assertEqual((m.no, m.nv), (1, 3))
            qp = m.e.copy()
            qp[:, 1:] += .5
            q = m.g.k[1]
            np.testing.assert_allclose(m.libbse_kernels(q), m.dense_kernels(q),
                                       atol=1e-11, rtol=0.)
            if getattr(mbpt, "shared_bse_input", False) and m.comm.size == 4:
                self.assertEqual(m._bse.native.shared_w, mesh == 3)
                self.assertEqual(m._bse.native.direct_v, mesh == 3)
            for tda in (False, True):
                ref = m.solve(qp, q, solver="numpy", tda=tda, nstates=2)
                got = m.solve(qp, q, solver="elpa", tda=tda, nstates=2)
                np.testing.assert_allclose(got.energies, ref.energies, atol=1e-11, rtol=0.)
                self.assertLess(got.residuals.max(), 1e-11)

    @unittest.skipUnless(getattr(mbpt, "finite_q", False), "needs finite-Q LibBSE")
    def test_coarse_screening(self):
        model = variant_model(mesh=4)
        # Use two actual samples of W. On the two-cell mesh the Nyquist
        # image is shared between R=+1 and -1, giving a cosine interpolant.
        w0, wh = model.wq[[model.gamma, model._momentum([.5, 0, 0])]]
        a, b = (w0 + wh)/2, (w0 - wh)/2
        blocks = {(i, j, (r, 0, 0)): w[si, sj] for r, w in enumerate((a, b))
                  for i, si in enumerate(model.aux) for j, sj in enumerate(model.aux)}
        screened = ((2, 1, 1), blocks)
        q = [.25, 0, 0]
        actual = model.libbse_kernels(q, screened=screened)
        if getattr(mbpt, "shared_bse_input", False) and model.comm.size <= 4:
            self.assertTrue(model._bse.native.shared_w)
            self.assertTrue(model._bse.native.direct_v)
        result = model.solve(model.e, q, screened=screened, tda=True)
        model.wq = a + np.cos(2*np.pi*model.g.k[:, 0, None, None])*b
        expected = model.dense_kernels(q)
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0.)
        np.testing.assert_allclose(result.energies, model.solve(model.e, q, tda=True).energies,
                                   atol=1e-11, rtol=0.)
        with self.assertRaisesRegex(ValueError, "w_mesh"):
            model.libbse_kernels(q, screened=((3, 1, 1), blocks))

    @unittest.skipUnless(hasattr(mbpt, "bse_kernels"), "needs LibBSE")
    def test_full_bse_and_tda(self):
        model, qp = self.model, self.gw["qp"]
        (xa, da, xb, db), _, order = folded_kernels(model)
        levels = qp.ravel()[order]
        no = model.nk*model.no
        gaps = (levels[None, no:] - levels[:no, None]).ravel()
        for spin, factor in (("singlet", 2), ("triplet", 0)):
            a = np.diag(gaps) + factor*xa - da
            b = factor*xb - db
            full = np.block([[a, b], [-b.conj(), -a.conj()]])
            for tda in (False, True):
                zero, plus, minus = [model.solve(qp, q, spin=spin, tda=tda) for q in model.g.k]
                self.assertEqual(zero.backend, "LibBSE")
                finite_backend = "LibBSE" if getattr(mbpt, "finite_q", False) else "dense RI"
                self.assertEqual(plus.backend, finite_backend)
                self.assertEqual(minus.backend, finite_backend)
                # The real-frequency continuation is done independently at k and -k.
                qp_error = abs(qp[1]-qp[2]).max()
                self.assertLess(qp_error, 2e-5)
                np.testing.assert_allclose(plus.energies, minus.energies,
                                           atol=2*qp_error+1e-11, rtol=0.)
                spectrum = np.concatenate([r.energies for r in (zero, plus, minus)])
                ref = np.linalg.eigvals(a if tda else full)
                self.assertLess(abs(ref.imag).max(), 1e-11)
                np.testing.assert_allclose(np.sort(spectrum), np.sort(ref.real)[-len(gaps):],
                                           rtol=0., atol=1e-11)
                for result in (zero, plus, minus):
                    self.assertGreater(result.energies.min(), 0.)
                    self.assertLess(result.residuals.max(), 1e-11)
                    x, y = result.x, result.y
                    self.assertEqual(bool(np.any(y)), not tda)
                    np.testing.assert_allclose(x.conj().T @ x - y.conj().T @ y,
                                               np.eye(len(x)), atol=1e-11, rtol=0.)
