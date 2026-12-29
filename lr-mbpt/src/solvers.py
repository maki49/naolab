"""Transition-space initial guesses, preconditioners and MPI operator application."""
from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.linalg import qr
from scipy.sparse.linalg import LinearOperator

from linalg import EigenpairConvergenceError, hermitian_eigenpairs, inverse_diagonal, solve_linear
from linalg.parallel import collective_solver, map_tasks, root_call


SOLVERS = ("iterative", "direct")


@dataclass(frozen=True)
class TDAEigenpairs:
    sector: object
    energies_ry: np.ndarray
    x: np.ndarray                 # (hole k, i, a) flattened in C order, then root
    residuals_ry: np.ndarray       # residuals in the space used by the eigensolver

    @property
    def spin_amplitudes(self):
        """Root-major views of each spin channel, with a singleton k axis at Gamma."""
        return self.sector.space.amplitudes(self.x.T)

    @property
    def amplitudes(self):
        return self.x.T.reshape(len(self.energies_ry), *self.sector.gaps.shape)


def casida_guess(gaps, count):
    """ABACUS closed-shell set_x_init in (hole k, occupied, virtual) order.

    Start at HOMO-LUMO. The first k point chooses the direction along each
    band-pair diagonal. At finite q its virtual energies are taken at k+q.
    """
    gaps = np.asarray(gaps)
    if gaps.ndim == 1:
        # Collinear transition spaces can have different sizes for up and down.
        x = np.zeros((gaps.size, count))
        x[np.argsort(gaps, kind="stable")[:count], np.arange(count)] = 1.
        return x
    if gaps.ndim == 2:
        gaps = gaps[None, :, :]
    if gaps.ndim != 3:
        raise ValueError("Expected gaps in (k, occupied, virtual) or (occupied, virtual) order")
    nk, no, nv = gaps.shape
    count = index(count)
    if not 1 <= count <= gaps.size:
        raise ValueError("Invalid number of Casida guess vectors")
    reverse = no >= 2 and nv >= 2 and gaps[0, -2, 0]-1e-5 > gaps[0, -1, 1]
    pairs = []
    for diagonal in range(no+nv-1):
        virtuals = range(max(0, diagonal-no+1), min(diagonal, nv-1)+1)
        for a in reversed(virtuals) if reverse else virtuals:
            i = no-1-diagonal+a
            pairs.append(i*nv+a)
        if len(pairs) >= count:
            break
    x = np.zeros((gaps.size, count))
    for state in range(count):
        k, pair = divmod(state, no*nv)
        x[k*no*nv + pairs[pair], state] = 1./nk
    return x


def _expanded_guess(gaps, width, previous):
    """Keep converged Ritz vectors and add independent low-gap directions."""
    guess = casida_guess(gaps, width)
    if previous is None:
        return guess
    if previous.shape[1] == width:
        return previous.copy()
    # A converged vector can coincide with any of the coordinate seeds. After
    # projection at least width - previous.shape[1] independent columns remain.
    projected = guess - previous @ (previous.conj().T @ guess)
    extra, _, _ = qr(projected, mode="economic", pivoting=True)
    return np.column_stack((previous, extra[:, :width-previous.shape[1]]))


def casida_roots(hamiltonian, gaps, nroots, tol, *, comm=None, independent=False, dtype=float,
                 solver="iterative", previous=None, trial_limit=None, initial_guess=None):
    """Solve the TDA block by operator iteration or explicit Hermitian diagonalization."""
    if solver not in SOLVERS:
        raise ValueError(f"Unknown Casida solver {solver!r}")
    gaps = np.asarray(gaps)
    n = gaps.size
    k = index(nroots)
    if not 1 <= k <= n:
        raise ValueError("Root count outside the transition space")
    if previous is not None and (previous.ndim != 2 or previous.shape[0] != n or previous.shape[1] >= k):
        raise ValueError("Expected fewer previous Ritz vectors than requested roots")
    if initial_guess is not None:
        if (previous is not None or initial_guess.ndim != 2 or initial_guess.shape[0] != n
                or not np.isfinite(initial_guess).all()):
            raise ValueError("Expected projected trial amplitudes in the current transition space")
        # Projection losses are physical diagnostics. Orthonormalize only a
        # private copy used for the eigensolver, dropping lost directions.
        basis, r, _ = qr(initial_guess, mode="economic", pivoting=True)
        rank = np.count_nonzero(abs(np.diag(r)) > 1.e-10)
        if rank:
            previous = basis[:, :min(k, rank)]
    independent = independent and comm is not None and comm.size > 1

    def solve(op):
        if solver == "direct" or k == n or (k == n-1 and np.issubdtype(op.dtype, np.complexfloating)):
            return hermitian_eigenpairs(op, k, method="eigh", tol=tol)

        def lanczos():
            # A single band-pair seed can miss whole symmetry sectors.
            v0 = np.random.default_rng(0).standard_normal(n)
            if previous is not None:
                v0 = previous.sum(axis=1) + 1.e-3*v0/np.sqrt(n)
            return hermitian_eigenpairs(op, k, method="eigsh", initial_guess=v0, tol=tol)

        if n < 5*k:
            # SciPy's LOBPCG would silently materialize the operator here.
            return lanczos()
        preconditioner = inverse_diagonal(gaps)

        def iterate(width):
            return hermitian_eigenpairs(op, k, method="lobpcg", preconditioner=preconditioner,
                                        initial_guess=_expanded_guess(gaps, width, previous), tol=tol)
        # Ranks with a replicated operator can apply additional native trial columns in parallel.
        width = max(k, min(comm.size, n//5)) if independent else k
        # A narrow pilot can stall inside a cluster. Allow the same maximum
        # trial width as a fixed-quota solve, still returning only k roots.
        maximum = 2*width if trial_limit is None else max(width, index(trial_limit))
        maximum = min(maximum, n//5)
        while True:
            try:
                return iterate(width)
            except EigenpairConvergenceError:
                if width == maximum:
                    # Clustered multiplets can exhaust independent block directions.
                    # Keep the fallback matrix-free and check the same true residual.
                    return lanczos()
                width = min(2*width, maximum)

    if isinstance(hamiltonian, np.ndarray):
        return solve(hamiltonian) if comm is None else root_call(comm, lambda: solve(hamiltonian))

    def apply_block(x):
        block = x.reshape(n, -1)
        columns = map_tasks(comm, block.shape[1], lambda j: hamiltonian(block[:, j]))
        result = np.column_stack(columns)
        return result[:, 0] if x.ndim == 1 else result

    def run(apply):
        op = LinearOperator((n, n), matvec=lambda x: apply(x.reshape(n)),
                            matmat=apply if independent else None, dtype=dtype)
        return solve(op)

    return collective_solver(comm, apply_block if independent else hamiltonian, run)


def solve_z(hessian, rhs, gaps, *, comm=None, solver="iterative"):
    """Static response in the full occupied–virtual space, with optional direct solve."""
    if solver not in SOLVERS:
        raise ValueError(f"Unknown Z-vector solver {solver!r}")
    n = rhs.size

    def solve(op):
        if solver == "direct":
            return solve_linear(op, rhs, method="solve")
        preconditioner = inverse_diagonal(gaps) if gaps is not None else None
        return solve_linear(op, rhs, method="minres", preconditioner=preconditioner,
                            initial_guess=np.zeros_like(rhs), tol=1e-14, maxiter=max(100, 5*n),
                            atol=1e-10*max(1., np.linalg.norm(rhs)))

    if isinstance(hessian, np.ndarray):
        return solve(hessian) if comm is None else root_call(comm, lambda: solve(hessian))

    def run(apply):
        return solve(LinearOperator((n, n), matvec=lambda x: apply(x.reshape(n)), dtype=rhs.dtype))

    return collective_solver(comm, hessian, run)
