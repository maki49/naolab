"""Scalar and collinear derivatives of the XC energy density in Hartree atomic units."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from ctypes.util import find_library
from functools import lru_cache

import numpy as np

from linalg.threads import cpu_workers
from .hybrids import Hybrid


HSE_SIGMA_FLOOR = 1e-6
_array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_ptr = ct.c_void_p


@lru_cache(maxsize=None)
def _library(path):
    # Configure the shared ctypes prototypes before starting any workers.
    lib = ct.CDLL(str(path or find_library("xc") or "libxc.so"))
    lib.xc_func_alloc.restype = _ptr
    lib.xc_func_init.argtypes = (_ptr, ct.c_int, ct.c_int)
    lib.xc_func_end.argtypes = lib.xc_func_free.argtypes = (_ptr,)
    lib.xc_func_end.restype = lib.xc_func_free.restype = None
    lib.xc_func_get_info.argtypes = (_ptr,)
    lib.xc_func_get_info.restype = _ptr
    lib.xc_func_info_get_flags.argtypes = (_ptr,)
    lib.xc_func_info_get_n_ext_params.argtypes = (_ptr,)
    lib.xc_func_set_ext_params.argtypes = (_ptr, _array)
    lib.xc_func_set_ext_params.restype = None
    lib.xc_func_set_dens_threshold.argtypes = (_ptr, ct.c_double)
    lib.xc_func_set_dens_threshold.restype = None
    return lib


@contextmanager
def _functional(lib, functional, polarized, order, parameters, threshold):
    """Each block owns its Libxc state, including hybrid parameters and cutoffs."""
    func = lib.xc_func_alloc()
    if not func:
        raise MemoryError("Libxc functional allocation failed")
    try:
        if lib.xc_func_init(func, functional, 2 if polarized else 1):
            raise ValueError(f"Libxc failed to initialize functional {functional}")
        try:
            info = lib.xc_func_get_info(func)
            if order == 3:
                # Calling KXC on a functional without this flag terminates the process.
                if not lib.xc_func_info_get_flags(info) & (1 << 3):
                    raise ValueError(f"Libxc functional {functional} needs a build with KXC enabled")
            if parameters is not None:
                if lib.xc_func_info_get_n_ext_params(info) != len(parameters):
                    raise ValueError("Unexpected Libxc external parameter count")
                lib.xc_func_set_ext_params(func, np.asarray(parameters, dtype=np.float64))
            if threshold is not None:
                lib.xc_func_set_dens_threshold(func, threshold)
            yield func
        finally:
            lib.xc_func_end(func)
    finally:
        lib.xc_func_free(func)


def _coefficients(rho, sigma, functional, library, order, threshold, parameters=None, *, energy=False, polarized=False):
    """Return density derivatives through order, ordered by the number of sigma derivatives."""
    if order not in (1, 2, 3):
        raise ValueError("Libxc derivative order must be 1, 2 or 3")
    rho = np.ascontiguousarray(rho, dtype=np.float64)
    if polarized and rho.shape[-1] != 2:
        raise ValueError("Polarized Libxc needs two density components")
    shape = rho.shape[:-1] if polarized else rho.shape
    inputs = [rho]
    family = "lda"
    if sigma is not None:
        sigma = np.ascontiguousarray(sigma, dtype=np.float64)
        if sigma.shape != (shape+(3,) if polarized else shape):
            raise ValueError("rho and sigma must have the same grid shape")
        inputs.append(sigma)
        family = "gga"

    lib = _library(library)
    points = rho.size//(2 if polarized else 1)
    # Split by grid point, keeping all spin components and packed derivatives
    # together. Write into final storage, including for a non-contiguous input.
    inputs = [a.reshape(-1, width) for a, width in zip(inputs, (2, 3) if polarized else (1, 1))]
    result, calls = [], []
    for degree, name in enumerate(("vxc", "fxc", "kxc")[:order], 1):
        count = degree + 1 if sigma is not None else 1
        # Polarized Libxc packs rr=(uu,ud,dd), rs=(2 x 3) and ss=(upper triangle).
        packed = ([2, 3], [3, 6, 6], [4, 9, 12, 10])
        widths = packed[degree-1][:count] if polarized else [1]*count
        if energy and degree == 1:
            name = "exc_vxc"
            widths.insert(0, 1)
        fields = [np.empty(shape if n == 1 else shape+(n,)) for n in widths]
        call = getattr(lib, f"xc_{family}_{name}")
        call.argtypes = [_ptr, ct.c_size_t] + [_array] * (len(inputs) + len(fields))
        call.restype = None
        calls.append((call, inputs + [a.reshape(-1, w) for a, w in zip(fields, widths)]))
        result.extend(fields)

    def evaluate(i):
        start, stop = points*i//blocks, points*(i+1)//blocks
        with _functional(lib, functional, polarized, order, parameters, threshold) as func:
            for call, arrays in calls:
                call(func, stop-start, *(a[start:stop] for a in arrays))

    # Vacuum is much cheaper than dense regions. Schedule several blocks per
    # worker, with enough grid points to amortize functional setup and dispatch.
    workers = min(cpu_workers(), points//8192)
    if workers <= 1:
        blocks = 1
        evaluate(0)
    else:
        blocks = min(8*workers, points//8192)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(evaluate, range(blocks)))
    return result


def collinear_xc(rho, sigma, functional, library=None, *, order=1, alpha=0., omega=.11):
    """Energy per electron and polarized derivatives with components on the last axis."""
    if isinstance(functional, Hybrid):
        fid, params = functional.libxc
        return _coefficients(rho, sigma, fid, library, order, 1e-10, params, energy=True, polarized=True)
    if functional == "lda" and sigma is None:
        ids = (1, 9)
    elif functional in ("pbe", "pbe0") and sigma is not None:
        ids = (101, 130)
    elif functional == "pbesol" and sigma is not None:
        ids = (116, 133)
    elif functional == "hse" and sigma is not None:
        return _coefficients(rho, sigma, 428, library, order, 1e-10, (alpha, omega, omega),
                             energy=True, polarized=True)
    else:
        raise ValueError("Expect LDA without sigma or PBE/PBEsol with (uu, ud, dd) gradients")
    x, c = (_coefficients(rho, sigma, fid, library, order, 1e-10, energy=True, polarized=True)
            for fid in ids)
    return tuple((1-alpha)*a+b for a, b in zip(x, c))


def ground_state_xc(rho, sigma, functional, libxc=None, *, alpha=0., omega=.11):
    """Energy per electron, v_rho and v_sigma in Hartree units for the scalar SCF.

    ABACUS's built-in PBE switches off the gradient correction in the
    low-density or small-gradient limit. Retain the uniform-gas energy there.
    """
    if isinstance(functional, Hybrid):
        fid, params = functional.libxc
        return _coefficients(rho, sigma, fid, libxc, 1, 1e-10, params, energy=True)
    if functional in ("lda", "pz"):
        if sigma is not None:
            raise ValueError("Pass sigma=None for LDA")
        ids = (1, 9)  # Slater exchange, Perdew-Zunger correlation
    elif functional == "hse" and sigma is not None:
        return _coefficients(rho, sigma, 428, libxc, 1, 1e-10, (alpha, omega, omega), energy=True)
    elif functional in ("pbe", "pbesol", "pbe0"):
        if sigma is None:
            raise ValueError("PBE/PBEsol needs the squared density gradient")
        if np.shape(sigma) != np.shape(rho):
            raise ValueError("rho and sigma must have the same grid shape")
        active = (np.asarray(rho) > 1e-6) & (np.asarray(sigma) >= 1e-10)
        sigma = np.where(active, sigma, 0.)
        ids = (116, 133) if functional == "pbesol" else (101, 130)
    else:
        raise ValueError(f"Unsupported ground-state XC functional {functional}")
    x, c = (_coefficients(rho, sigma, fid, libxc, 1, 1e-10, energy=True) for fid in ids)
    total = [(1-alpha)*left + right for left, right in zip(x, c)]
    return total[0], total[1], np.where(active, total[2], 0.) if sigma is not None else None


def derivatives_lda(density, library=None, order=3, *, density_cutoff=0., density_threshold=1e-14):
    """Slater/PZ vxc, fxc and kxc, through the requested order. Cutoff masks the output."""
    rho = np.asarray(density)
    x = _coefficients(rho, None, 1, library, order, density_threshold)
    c = _coefficients(rho, None, 9, library, order, density_threshold)
    for part, correlation in zip(x, c):
        part += correlation
        if density_cutoff:
            part[rho <= density_cutoff] = 0.
    return x


def hse_coefficients(rho, sigma, alpha, omega, libxc, order, density_threshold):
    """Raw HSE06 derivatives at the supplied density and squared gradient."""
    return range_coefficients(rho, sigma, Hybrid("hse", 0., alpha, omega), libxc, order, density_threshold)


def range_coefficients(rho, sigma, model, libxc, order, density_threshold):
    fid, params = model.libxc
    return _coefficients(rho, sigma, fid, libxc, order, density_threshold, params)


def pbe_coefficients(rho, sigma, libxc, order, density_threshold, *, alpha=0., functional="pbe"):
    """Local PBE, PBEsol or PBE0 derivatives, with fraction alpha of GGA exchange removed."""
    if functional not in ("pbe", "pbesol", "pbe0"):
        raise ValueError(f"Unsupported PBE-family functional {functional}")
    ix, ic = (116, 133) if functional == "pbesol" else (101, 130)
    x = _coefficients(rho, sigma, ix, libxc, order, density_threshold)
    c = _coefficients(rho, sigma, ic, libxc, order, density_threshold)
    return tuple((1-alpha)*left + right for left, right in zip(x, c))


def lr_sigma_floor(name):
    """Regularize HSE06 and roundoff at stationary points of LC-wPBE (Libxc 478)."""
    if name == "hse":
        return HSE_SIGMA_FLOOR
    if name in ("rsh", "lc_wpbe"):
        return 1.e-20
    return 0.


def scalar_gga(rho, sigma, functional, libxc=None, *, order=2, ground=False):
    """Scalar vxc/fxc/kxc and d(sigma_eff)/d(sigma) for the same local model.

    PBE ground and response share the low-gradient switch. HSE06 LR uses
    the ABACUS floor only in the argument to Libxc, preserving explicit gradients.
    """
    if isinstance(functional, Hybrid) and functional.name != "pbe0":
        floor = 0. if ground else lr_sigma_floor(functional.name)
        mask = sigma > floor if floor else True
        s = np.maximum(sigma, floor) if floor else sigma
        # Some LRC PBE models have divergent KXC below the SCF density cutoff.
        # Use the same vacuum domain for all their response orders.
        cutoff = 1e-14 if functional.name == "hse" and order > 1 else 1e-10
        fields = range_coefficients(rho, s, functional, libxc, order, cutoff)
        return fields, mask
    alpha = functional.full if isinstance(functional, Hybrid) else 0.
    if not ground and isinstance(functional, Hybrid):
        # Keep the Libxc PBE0 LR convention used by finite-Q and native DDH.
        return pbe_coefficients(rho, sigma, libxc, order, 1.e-14, alpha=alpha), True
    active = (rho > 1.e-6) & (sigma >= 1.e-10)
    fields = pbe_coefficients(abs(rho), np.where(active, sigma, 0.), libxc, order, 1.e-10, alpha=alpha)
    # Differentiating the switch within a smooth interval removes every
    # derivative containing at least one sigma index on its inactive branch.
    return tuple(f if i in (0, 2, 5) else np.where(active, f, 0.) for i, f in enumerate(fields)), active


def pbe_derivatives(rho, sigma, libxc=None, *, alpha=0., functional="pbe"):
    """PBE/PBEsol/PBE0 local response (v_sigma, f_rhorho, f_rhosigma, f_sigmasigma)."""
    return pbe_coefficients(rho, sigma, libxc, 2, 1e-14, alpha=alpha, functional=functional)[1:]


def hse_derivatives(rho, sigma, alpha, omega, libxc=None):
    """HSE06 LR response coefficients evaluated with the ABACUS sigma floor."""
    fields = hse_coefficients(rho, np.maximum(sigma, HSE_SIGMA_FLOOR), alpha, omega, libxc, 2, 1e-14)[1:]
    if not all(np.isfinite(field).all() for field in fields):
        raise FloatingPointError("Non-finite Libxc HSE response coefficients")
    return tuple(fields)
