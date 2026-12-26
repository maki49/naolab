"""End-to-end checks of optional symmetry-adapted SCF paths, also under MPI."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dft import run_scf
from dft.test.test_symmetry import occupied
from dft.test.verify_scf import ROOT, prepare, si_input


@unittest.skipUnless(find_spec("stateid") and find_spec("spgrep"), "requires stateid[symmetry]")
class AdaptedSCF(unittest.TestCase):
    def compare(self, case, **options):
        common = dict(symmetry=1, forces=True, project_vxc=True, return_potential=True)
        ref = run_scf(case, **common)
        result = run_scf(case, **common, **options)
        self.assertTrue(ref["converged"] and result["converged"])
        for key in ("energy_Ry", "exx_Ry", "eigenvalues_Ry", "density", "forces_Ry_per_bohr",
                    "occupations", "local_potential_Ry", "exchange_potential_Ry", "vxc_Ry",
                    "kpoints", "weights", "irreducible_indices"):
            if key in ref:
                np.testing.assert_allclose(result[key], ref[key], atol=3.e-9, rtol=0., err_msg=key)
        np.testing.assert_allclose(occupied(result), occupied(ref), atol=3.e-9, rtol=0.)
        return result

    @unittest.skipUnless(find_spec("pylri"), "requires pylri")
    def test_low_rank_representatives_and_projected_matrix(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            si_input(case, hybrid=True)
            for kernel in ("ao", "ri"):
                self.compare(case, symmetry_exchange=kernel, low_rank_exchange="all")

    def test_shifted_mesh_partial_spectrum(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            si_input(case, nbands=4)
            result = self.compare(case, symmetry_basis=True)
            self.assertEqual(result["coefficients"].shape, (8, 8, 4))
            self.assertLess(result["max_symmetry_block"], 8)
            with self.assertRaisesRegex(ValueError, "hybrid functional"):
                run_scf(case, symmetry_exchange="matrix")
            with self.assertRaisesRegex(ValueError, "symmetry=1"):
                run_scf(case, symmetry=0, symmetry_basis=True)

    @unittest.skipUnless(find_spec("pylri"), "requires periodic RI")
    def test_unitary_little_group_hybrid(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            si_input(case, hybrid=True)
            result = self.compare(case, symmetry_basis=True, exx_symmetry_realspace=True)
            self.assertEqual(result["max_symmetry_block"], 2)
            self.assertLess(result["irreducible_exchange_blocks"], result["exchange_blocks"])

    def test_shifted_mesh_samples_and_budget(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            si_input(case, nbands=4)
            result = self.compare(case, symmetry_grid="orbitals")
            self.assertEqual(result["symmetry_grid"], "orbitals")
            sampled = result["density"]
            result = run_scf(case, symmetry_grid="auto", symmetry_memory_mib=1)
            self.assertEqual(result["symmetry_grid"], "ao")
            np.testing.assert_allclose(result["density"], sampled, atol=2.e-10)
            with self.assertRaisesRegex(MemoryError, "symmetry_memory_mib"):
                run_scf(case, symmetry_grid="table", symmetry_memory_mib=1)

    @unittest.skipUnless(find_spec("pylri"), "requires periodic RI")
    def test_cached_integrals_and_analytic_forces(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            si_input(case, hybrid=True)
            result = self.compare(case, symmetry_grid="table", symmetry_exchange="matrix")
            self.assertEqual(result["symmetry_grid"], "table")
            self.assertEqual(result["symmetry_exchange"], "matrix")
            self.assertEqual(result["invariant_density_size"], 20)
            (case/"KPT").write_text((case/"KPT").read_text().replace("Gamma", "MP"))
            with self.assertRaisesRegex(ValueError, "Gamma-centered"):
                run_scf(case, symmetry_exchange="matrix")
            result = run_scf(case, symmetry_exchange="auto", symmetry_grid="orbitals")
            self.assertEqual(result["symmetry_exchange"], "ao")
            self.assertEqual(result["symmetry_grid"], "orbitals")
            self.assertTrue(result["converged"])

    @unittest.skipUnless(find_spec("pylri"), "requires periodic RI")
    def test_gamma_exchange_only(self):
        with TemporaryDirectory() as tmp:
            case = Path(tmp)/"pbe0"
            prepare(case, "pbe0")
            result = self.compare(case, symmetry_exchange="matrix")
            self.assertEqual(result["symmetry_grid"], "ao")
            self.assertEqual(result["symmetry_exchange"], "matrix")
            self.assertEqual(len(result["kpoints"]), 1)

    @unittest.skipUnless(find_spec("pylri"), "requires periodic RI")
    def test_no_native_contractions_in_cached_scf(self):
        from unittest.mock import patch

        case = ROOT/"dfpt/examples/h2-ddh"
        with (patch("dft.src.density.density", side_effect=AssertionError),
              patch("dft.src.scf.vlocal", side_effect=AssertionError),
              patch("dft.src.exchange.Fock.__init__", side_effect=AssertionError)):
            result = run_scf(case, symmetry_grid="auto", symmetry_exchange="auto", forces=False)
        self.assertTrue(result["converged"])
        self.assertEqual(result["symmetry_exchange"], "matrix")
        self.assertEqual(result["symmetry_grid"], "table")
        self.assertAlmostEqual(result["energy_Ry"], -2.397117410993386, delta=1.e-9)

    @unittest.skipUnless(find_spec("pylri"), "requires periodic RI")
    def test_nonzero_force_with_one_fit(self):
        from unittest.mock import patch
        from ri.integrals import ri_tables
        from pyabacus.ModuleRI import RIIntegrator

        case = ROOT/"dfpt/examples/h2-ddh"
        ref = run_scf(case, symmetry=1, forces=True)
        self.assertGreater(abs(ref["forces_Ry_per_bohr"][1, 0]), 1.e-2)
        for kernel, grid in (("ri", "orbitals"), ("ri-aux", "table")):
            if kernel == "ri-aux" and not hasattr(RIIntegrator, "auxiliary_indices"):
                continue
            with (patch("ri.integrals.ri_tables", wraps=ri_tables) as fit,
                  patch("dft.src.forces.fvl", side_effect=AssertionError("full grid")),
                  patch("dft.src.scf.Fock", side_effect=AssertionError("AO refit"))):
                state = run_scf(case, forces=True, symmetry_exchange=kernel, symmetry_grid=grid)
            self.assertEqual(fit.call_count, 1)
            self.assertTrue(state["converged"])
            np.testing.assert_allclose(state["forces_Ry_per_bohr"], ref["forces_Ry_per_bohr"],
                                       atol=1.e-9, rtol=0.)

    @unittest.skipUnless(find_spec("pylri"), "requires periodic RI")
    def test_fixed_density_exchange_derivative(self):
        from types import SimpleNamespace

        from dft.src.exchange import Fock, expectation
        from dft.src.inputs import System
        from dft.src.scf import _Orbitals
        from periodic.domain import GridDomain
        from linalg.parallel import get_comm
        from symbasis.options import Integrals

        case = ROOT/"dfpt/examples/h2-ddh"
        g, comm = System(case), get_comm()
        g.symmetry, g.cal_force = 1, True
        domain = GridDomain(g.mesh, comm if comm.size > 1 else None)
        orb = _Orbitals(g, domain, comm, "cpu", symmetry_basis=True, integrals=Integrals(exchange="ri"))
        dm = np.broadcast_to([[.6, .35], [.35, .6]], orb.s.shape)
        cache = orb.integrals
        p = cache.mapping.pack_density(dm)
        force = orb.sym.forces(domain.sum(cache.explicit_force(orb, p, None)))

        # Displace just one atom. Keep the full AO density fixed, without
        # differentiating a change of frame or a new SCF solution.
        full = orb.sym.matrices([dm])
        bare = System(case)
        ao = SimpleNamespace(g=bare, domain=domain, offsets=orb.offsets, comm=comm, sym=None, gamma=False)

        def energy(dx):
            bare.sites[1, 0] = g.sites[1, 0]+dx
            kx = Fock(ao, "libri", "cpu").matrix(full)
            return .5*expectation(kx, full, bare.weights)

        h = 1.e-4
        self.assertGreater(abs(force[1, 0]), 1.e-2)
        self.assertAlmostEqual(force[1, 0], (energy(-h)-energy(h))/(2*h), delta=5.e-7)

    @unittest.skipUnless(find_spec("pylri"), "requires periodic RI")
    def test_factorized_exchange(self):
        from unittest.mock import patch

        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            si_input(case, hybrid=True)
            with patch("ri.products.PairProducts.direct", side_effect=AssertionError("dense RI")):
                result = self.compare(case, symmetry_exchange="ri", symmetry_grid="orbitals")
            self.assertEqual(result["symmetry_exchange"], "ri")
            with patch("ri.products.PairProducts.fit", return_value=None):
                with self.assertRaisesRegex(MemoryError, "RI half transforms"):
                    run_scf(case, symmetry_exchange="ri")

    @unittest.skipUnless(find_spec("pylri"), "requires periodic RI")
    def test_auxiliary_selection_and_exchange(self):
        from unittest.mock import patch
        from pyabacus.ModuleRI import RIIntegrator
        if not hasattr(RIIntegrator, "auxiliary_indices"):
            self.skipTest("requires RI auxiliary indices")
        from dft.src.adapted import prepare_integrals
        from dft.src.inputs import System
        from dft.src.scf import _Orbitals
        from periodic.domain import GridDomain
        from linalg.parallel import get_comm
        from symbasis.options import Integrals
        from symbasis.auxiliary import _Vertex, _auxiliary_operations

        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            si_input(case, hybrid=True)
            g, comm = System(case), get_comm()
            g.symmetry = 1
            domain = GridDomain(g.mesh, comm if comm.size > 1 else None)
            orb = _Orbitals(g, domain, comm, "cpu", symmetry_basis=True)
            # Inspect every nontrivial pair even if small GEMMs favour plain RI.
            with patch("symbasis.auxiliary._prefer_blocks", return_value=True):
                aux = prepare_integrals(orb, Integrals(exchange="ri-aux"))
            ref = prepare_integrals(orb, Integrals(exchange="matrix"))
            op, mapping = aux.kernel, aux.mapping
            rng = np.random.default_rng(300)
            z = rng.normal(size=mapping.size)+1j*rng.normal(size=mapping.size)
            np.testing.assert_allclose(op.apply(mapping, z), ref.kernel @ z, atol=2.e-10, rtol=0.)
            # Independently rotate ALL vertices before screening. Test zero
            # blocks, including nonsymmorphic phases at the zone boundary.
            products = op.products
            full = slice(None)
            missing = 0
            for first, second, _, _ in op.plans:
                k, l = first[0], second[0]
                a, b = op.frames[first], op.frames[second]
                order = np.count_nonzero(op.stabilizers[:, k] & op.stabilizers[:, l])
                q = tuple((products.indices[l]-products.indices[k]) % products.mesh)
                raw = products.vertex(k, l, full)
                tiled = _Vertex(products, k, l, full, full, a, b, width=3)
                for channel in op.channels[q]:
                    allowed = a.allowed(b, channel.character, order)
                    v = (channel.z.conj().T @ raw).reshape(-1, len(a.z), len(b.z))
                    projected = a.z.conj().T @ v @ b.z
                    for i, j, data in tiled.project(channel.z, allowed):
                        np.testing.assert_allclose(data, projected[:, i, j], atol=2.e-11, rtol=0.)
                    for i in a.slices:
                        for j in b.slices:
                            if (i, j) not in allowed:
                                missing += 1
                                np.testing.assert_allclose(projected[:, i, j], 0., atol=1.e-9, rtol=0.)
            self.assertGreater(missing, 0)
            products.auxiliary = None
            with self.assertRaisesRegex(RuntimeError, "auxiliary_indices"):
                list(_auxiliary_operations(mapping.operations, products))

    @unittest.skipUnless(find_spec("pylri"), "requires periodic RI")
    def test_random_hermitian_and_time_reversal(self):
        from ao import fvl, pack_density
        from dft.src.adapted import prepare_integrals
        from dft.src.exchange import Fock
        from dft.src.inputs import System
        from dft.src.scf import _Orbitals
        from periodic.domain import GridDomain
        from linalg.parallel import get_comm
        from symbasis.derivatives import InvariantDerivatives
        from symbasis.options import Integrals

        with TemporaryDirectory() as tmp:
            case = Path(tmp)
            si_input(case, hybrid=True)
            g, comm = System(case), get_comm()
            g.symmetry, g.cal_force = 1, True
            g.grad_thresholds = dict(c_threshold=1.e-3, v_threshold=1.e-3)
            # A generic origin excludes nontrivial FFT rotations. The two
            # unitary stars at +/- 1/3 are only related by conjugation.
            g.sites += np.array([.037, .083, .021])
            g.k = np.array([[0., 0., 0.], [1/3, 0., 0.], [-1/3, 0., 0.]])
            g.weights = np.ones(3)/3
            domain = GridDomain(g.mesh, comm if comm.size > 1 else None)
            orb = _Orbitals(g, domain, comm, "cpu", symmetry_basis=True)
            self.assertEqual(len(g.k), 2)
            rng = np.random.default_rng(317)
            x = rng.normal(size=orb.s.shape)+1j*rng.normal(size=orb.s.shape)
            dm = x+x.conj().swapaxes(-1, -2)
            v = rng.normal(size=g.mesh)[domain.real_slice].copy()
            fock = Fock(orb, "libri", "cpu")
            reference = fock.matrix([dm])
            potential = orb.project(v)
            projected = prepare_integrals(orb, Integrals("orbitals", "matrix"))
            mapping = projected.mapping
            self.assertEqual(mapping.size, 3*orb.grid.nao**2)
            p = mapping.pack_density(dm)
            np.testing.assert_allclose(mapping.project(mapping.partners(p)), p, atol=1.e-12)
            np.testing.assert_allclose(projected.exchange(p), reference, atol=3.e-10, rtol=0.)
            # A complex indefinite density exercises the signs of the copy
            # eigenvalues. Neither the physical grid nor bond forces vanish.
            streamed = prepare_integrals(orb, Integrals("table", "ri"))
            products = streamed.kernel.products
            self.assertGreater(products.gradient_bytes, 0)
            derivative = InvariantDerivatives(streamed.mapping, p, products.coeff)
            force = domain.sum(derivative.exchange_force(streamed.kernel, reduce_pairs=False,
                                                          strip_bytes=4096))
            np.testing.assert_allclose(force, fock.force([dm]), atol=3.e-10, rtol=0.)
            np.testing.assert_allclose(force.sum(axis=0), 0., atol=1.e-12)
            packed = pack_density(orb.grid, dm*g.weights[:, None, None], orb.offsets, kpoints=g.k)
            expected = domain.sum(fvl(orb.grid, v, packed, packed=True))
            actual = domain.sum(derivative.grid_force(streamed.grid, orb.grid, v))
            np.testing.assert_allclose(actual, expected, atol=3.e-10, rtol=0.)
            from pyabacus.ModuleRI import RIIntegrator
            if hasattr(RIIntegrator, "auxiliary_indices"):
                streamed = prepare_integrals(orb, Integrals(exchange="ri-aux"))
                self.assertFalse(streamed.kernel.channels)
                np.testing.assert_allclose(streamed.exchange(p), reference, atol=3.e-10, rtol=0.)
            np.testing.assert_allclose(projected.project(v), potential, atol=3.e-10, rtol=0.)
            charge = projected.density(p)
            trace = np.einsum("k,kij,kji->", g.weights, dm, potential).real
            self.assertAlmostEqual(domain.sum(np.sum(v*charge))*orb.grid.grid_weight, trace, delta=2.e-10)
