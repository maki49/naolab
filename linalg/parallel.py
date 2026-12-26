"""MPI task distribution, device selection and collective linear operators."""
import os

import numpy as np
from scipy.sparse.linalg import LinearOperator

from .solvers import hermitian_eigenpairs


class _Serial:
    rank = 0
    size = 1


def get_comm(comm=None):
    if comm is not None:
        return comm
    try:
        from mpi4py import MPI
    except ModuleNotFoundError as error:
        if error.name != 'mpi4py':
            raise
        if any(int(os.environ.get(key, '1')) > 1
               for key in ('PMI_SIZE', 'PMIX_JOB_SIZE', 'OMPI_COMM_WORLD_SIZE')):
            raise RuntimeError('Install mpi4py for a multi-process run') from error
        return _Serial()
    return MPI.COMM_WORLD


def root_call(comm, function, *, root=0, buffers=False):
    """Execute once and return the result everywhere. Use buffers for large RI arrays."""
    if comm.size == 1:
        return function()
    error, value = None, None
    if comm.rank == root:
        try:
            value = function()
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
    error = comm.bcast(error, root=root)
    if error is not None:
        raise RuntimeError(f'rank {root} failed: {error}')
    if buffers:
        from mpi4py.util import pkl5
        return pkl5.Intracomm(comm).bcast(value, root=root)
    return comm.bcast(value, root=root)


def map_tasks(comm, count, function):
    """Evaluate each independent index on one rank; return in input order everywhere."""
    if comm.size == 1:
        return [function(i) for i in range(count)]
    error, local = None, []
    try:
        for index in range(comm.rank, count, comm.size):
            local.append(function(index))
    except Exception as exc:
        error = f'task {index} on rank {comm.rank}: {type(exc).__name__}: {exc}'
    batches = comm.allgather((error, local))
    ordered = [None] * count
    for rank, (error, values) in enumerate(batches):
        if error is not None:
            raise RuntimeError(error)
        ordered[rank::comm.size] = values
    return ordered


def configure_device(comm, device):
    """Use the same visible CUDA device as LibDDLA 0.0.7 on MPI.COMM_SELF."""
    if device != 'cuda':
        return
    import ctypes
    from mpi4py import MPI

    # DDLA selects again when LibRI creates its GPU queue. A reordered MPI
    # communicator must retain the launcher's node-local process numbering.
    local_rank = 0
    if MPI.COMM_WORLD.size > 1:
        for key in ('OMPI_COMM_WORLD_LOCAL_RANK', 'MPI_LOCALRANKID',
                    'MV2_COMM_WORLD_LOCAL_RANK', 'PALS_LOCAL_RANKID'):
            try:
                rank = int(os.environ[key])
            except (KeyError, ValueError):
                continue
            if rank >= 0:
                local_rank = rank
                break
    error = None
    try:
        from pyabacus.ModuleGint import _gint_pack
        runtime = ctypes.CDLL(_gint_pack.__file__)
        count = ctypes.c_int()
        if runtime.cudaGetDeviceCount(ctypes.byref(count)) or count.value == 0:
            raise RuntimeError('no visible CUDA device')
        index = local_rank % count.value
        if runtime.cudaSetDevice(index):
            raise RuntimeError(f'cudaSetDevice({index}) failed')
    except (ImportError, OSError, AttributeError, RuntimeError) as exc:
        error = f'CUDA selection on rank {comm.rank}: {exc}'
    for message in comm.allgather(error):
        if message is not None:
            raise RuntimeError(message)


def collective_solver(comm, action, solve):
    """Drive the SciPy solver on rank zero; each matvec is evaluated collectively."""
    def evaluate(x):
        try:
            value = action(x)
            error = None
        except Exception as exc:
            value, error = None, f"rank {comm.rank}: {type(exc).__name__}: {exc}"
        for error in comm.allgather(error):
            if error is not None:
                raise RuntimeError(error)
        return value

    def driver():
        def apply(x):
            comm.bcast(x, root=0)
            return evaluate(x)
        try:
            return solve(apply)
        finally:
            comm.bcast(None, root=0)
    if comm is None or comm.size == 1:
        return solve(action)
    if comm.rank:
        while True:
            x = comm.bcast(None, root=0)
            if x is None:
                break
            try:
                evaluate(x)
            except RuntimeError:
                # The driver also received the error and will broadcast the stop marker.
                continue
    return root_call(comm, driver)


def collective_roots(comm, action, n, k, tol, *, dtype=float):
    """Lowest eigenpairs of a distributed Hermitian operator without a diagonal."""
    def solve(apply):
        op = LinearOperator((n, n), matvec=lambda x: apply(x.reshape(n)), dtype=dtype)
        return hermitian_eigenpairs(op, k, method="eigsh", initial_guess=np.arange(1., n+1), tol=tol)
    return collective_solver(comm, action, solve)
