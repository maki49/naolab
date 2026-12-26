"""Initial transition order, inverse-gap application and convergence of partial spectra."""
import unittest
from unittest.mock import patch

import numpy as np

from linalg import EigenpairConvergenceError, hermitian_eigenpairs, inverse_diagonal, solve_linear
from lr.solvers import _expanded_guess, casida_guess, casida_roots, solve_z


class ResponseSolvers(unittest.TestCase):
    def test_narrow_pilot_can_widen_without_requesting_extra_roots(self):
        gaps = np.linspace(1., 4., 100)
        widths = []

        def clustered(op, k, **kw):
            widths.append(kw["initial_guess"].shape[1])
            if widths[-1] < 6:
                raise EigenpairConvergenceError("clustered pilot")
            return hermitian_eigenpairs(op, k, **kw)

        perturbation = np.random.default_rng(5).normal(size=(100, 100))
        a = np.diag(gaps) + .003*(perturbation + perturbation.T)
        with patch("lr.solvers.hermitian_eigenpairs", side_effect=clustered):
            e, _, _ = casida_roots(lambda x: a @ x, gaps, 1, 1e-8, trial_limit=6)
        self.assertEqual(widths, [1, 2, 4, 6])
        np.testing.assert_allclose(e, np.linalg.eigvalsh(a)[:1], atol=1e-12)

    def test_expand_orthogonal_to_converged_low_gap_seeds(self):
        gaps = np.arange(1., 65.)
        previous = np.zeros((64, 2), complex)
        previous[0, 0] = 1j
        previous[1:3, 1] = np.array([1, 1j])/np.sqrt(2.)
        previous.setflags(write=False)
        guess = _expanded_guess(gaps, 5, previous)
        np.testing.assert_array_equal(guess[:, :2], previous)
        np.testing.assert_allclose(guess.conj().T @ guess, np.eye(5), atol=1e-14)
        np.testing.assert_array_equal(guess[5:], 0.)
        for shape in ((64,), (64, 3), (63, 2)):
            with self.assertRaisesRegex(ValueError, "previous Ritz"):
                casida_roots(np.diag(gaps), gaps, 3, 1e-9, previous=np.zeros(shape))

    def test_partial_spectrum_stays_matrix_free(self):
        # Even for H2O's 8 transitions and 2 roots (too few rows for LOBPCG).
        gaps = np.arange(1., 9.)
        a = np.diag(gaps) + 0.025
        with patch("linalg.solvers._dense_matrix", side_effect=AssertionError("assembled a matrix")):
            roots, _, residual = casida_roots(lambda x: a @ x, gaps, 2, 1e-12)
            z = solve_z(lambda x: a @ x, gaps, gaps)
        np.testing.assert_allclose(roots, np.linalg.eigvalsh(a)[:2], atol=1e-12)
        np.testing.assert_allclose(a @ z, gaps, atol=1e-12)
        self.assertLess(residual.max(), 1e-12)

    def test_disconnected_small_block_uses_iterative_restart(self):
        # Two native seeds are already exact eigenstates at k=0. The lower
        # pair is elsewhere, and 12 rows cannot fit an augmented LOBPCG block.
        gaps = np.array([[6., 7., 8., 9.], [1., 2., 3., 4.], [10., 11., 12., 13.]])[:, None, :]
        with patch("linalg.solvers._dense_matrix", side_effect=AssertionError("assembled a matrix")):
            roots, _, _ = casida_roots(lambda x: gaps.ravel()*x, gaps, 2, 1e-12)
        np.testing.assert_allclose(roots, [1., 2.], atol=1e-12)

    def test_explicit_operator_and_z_solve(self):
        gaps = np.linspace(.5, 2., 65)
        a = np.diag(gaps) + .03j*np.triu(np.ones((65, 65)), 1)
        a = (a + a.conj().T)/2
        columns = []

        def apply(x):
            self.assertEqual(x.shape, gaps.shape)
            columns.append(x.argmax())
            return a @ x

        roots, _, residual = casida_roots(apply, gaps, 3, 1e-12, solver="direct", dtype=complex)
        self.assertEqual(columns, list(range(len(gaps))))
        np.testing.assert_allclose(roots, np.linalg.eigvalsh(a)[:3], atol=1e-12)
        self.assertLess(residual.max(), 1e-12)
        rhs = np.arange(len(gaps), dtype=float)
        for h in (a.real, lambda x: gaps*x):
            with patch("lr.solvers.solve_linear", wraps=solve_linear) as linear:
                z = solve_z(h, rhs, gaps, solver="direct")
            self.assertEqual(linear.call_args.kwargs["method"], "solve")
            np.testing.assert_allclose(z, rhs/gaps, atol=1e-12)

    def test_invalid_solver(self):
        with self.assertRaisesRegex(ValueError, "Casida"):
            casida_roots(np.eye(5), np.ones(5), 1, 1e-10, solver="invalid")
        with self.assertRaisesRegex(ValueError, "Z-vector"):
            solve_z(np.eye(5), np.ones(5), np.ones(5), solver="invalid")

    def test_native_pair_order_and_k_amplitudes(self):
        # First k point sets the traversal, even when the next k has much smaller gaps.
        for shift, order in ((0.5e-5, [4, 0, 5, 1, 6, 2, 7, 3]),
                             (2.0e-5, [4, 5, 0, 6, 1, 7, 2, 3])):
            first = np.array([2.+shift, 1.])[:, None] + np.arange(4.)
            gaps = np.stack((first, 0.1*first))
            guess = casida_guess(gaps, 11)
            expected = np.zeros((16, 11))
            expected[order + [8+p for p in order[:3]], np.arange(11)] = 0.5
            np.testing.assert_array_equal(guess, expected)
        for shape, indices in (((3, 1), [2, 1, 0]), ((1, 3), [0, 1, 2])):
            np.testing.assert_array_equal(casida_guess(np.ones(shape), 3), np.eye(3)[:, indices])

    def test_complex_casida_passes_native_guess_and_gap_inverse(self):
        rng = np.random.default_rng(53)
        gaps = np.arange(1., 41.).reshape(2, 4, 5)
        u, _ = np.linalg.qr(rng.normal(size=(40, 40)) + 1j*rng.normal(size=(40, 40)))
        values = np.r_[.3, .3, np.linspace(.8, 3., 38)]
        a = (u*values) @ u.conj().T
        with patch("lr.solvers.hermitian_eigenpairs", wraps=hermitian_eigenpairs) as solver:
            roots, x, residual = casida_roots(lambda v: a @ v, gaps, 2, 1e-10, dtype=complex)
        options = solver.call_args_list[0].kwargs
        np.testing.assert_array_equal(options["initial_guess"], casida_guess(gaps, 2))
        np.testing.assert_allclose(options["preconditioner"] @ a[:, :2], a[:, :2]/gaps.reshape(-1, 1))
        self.assertEqual(options["method"], "lobpcg")
        np.testing.assert_allclose(roots, values[:2], atol=1e-12)
        np.testing.assert_allclose(np.linalg.svd(u[:, :2].conj().T @ x, compute_uv=False), 1., atol=1e-12)
        self.assertLess(residual.max(), 1e-9)

    def test_low_roots_outside_first_k_point(self):
        # With zero interaction the native guesses are already exact excited states.
        # Their zero residual alone cannot identify the global lowest doublet.
        gaps = np.r_[np.arange(5., 25.), 1., 1., np.arange(3., 21.)].reshape(4, 2, 5)
        for h in (np.diag(gaps.ravel()), lambda x: gaps.ravel()*x):
            roots, x, residual = casida_roots(h, gaps, 2, 1e-11)
            np.testing.assert_allclose(roots, [1., 1.], atol=1e-13)
            np.testing.assert_allclose(x[20:22] @ x[20:22].T, np.eye(2), atol=1e-13)
            self.assertLess(residual.max(), 1e-11)

    def test_initial_block_can_be_reused(self):
        gaps = np.linspace(1., 2., 24).reshape(2, 2, 6)
        a = np.diag(gaps.ravel()) + 0.03
        guess = casida_guess(gaps, 2)
        guess.setflags(write=False)
        roots, _, _ = hermitian_eigenpairs(a, 2, initial_guess=guess, preconditioner=inverse_diagonal(gaps))
        np.testing.assert_allclose(roots, np.linalg.eigvalsh(a)[:2], atol=1e-12)
        np.testing.assert_array_equal(guess, casida_guess(gaps, 2))

    def test_z_uses_zero_guess_and_full_gap_inverse(self):
        gaps = np.array([[1., 3., 6.], [0.5, 1.5, 4.]])
        hessian = np.diag(gaps.ravel()) + 0.2
        rhs = np.arange(6.)
        for h in (hessian, lambda x: hessian @ x):
            with patch("lr.solvers.solve_linear", wraps=solve_linear) as solver:
                z = solve_z(h, rhs, gaps)
            options = solver.call_args.kwargs
            self.assertEqual(options["method"], "minres")
            np.testing.assert_array_equal(options["initial_guess"], np.zeros(6))
            np.testing.assert_allclose(options["preconditioner"] @ rhs, rhs/gaps.ravel())
            np.testing.assert_allclose(z, np.linalg.solve(hessian, rhs), atol=1e-13)

    def test_nonzero_linear_initial_guess(self):
        rng = np.random.default_rng(9)
        a = rng.normal(size=(32, 32))
        a = a.T @ a + np.eye(32)
        for method in ("gmres", "minres"):
            exact = rng.normal(size=32)
            if method == "gmres":
                exact = exact + 1j*rng.normal(size=32)
            iterations = []
            x = solve_linear(a, (a @ exact)[:, None], method=method, preconditioner=inverse_diagonal(a.diagonal()),
                             initial_guess=exact.copy(), callback=iterations.append, maxiter=1)
            np.testing.assert_array_equal(x, exact)
            self.assertEqual(iterations, [])
