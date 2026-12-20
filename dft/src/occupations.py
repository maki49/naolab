"""Unweighted band occupations and the free-energy correction in Ry."""
import numpy as np
from scipy.special import erfc, expit, xlogy


_METHODS = {"fermi-dirac": "fd", "gaussian": "gauss", "methfessel-paxton": "mp",
            "cold": "mv", "marzari-vanderbilt": "mv"}


def smearing_settings(inp):
    method = inp.get("smearing_method", "fixed").lower()
    method = _METHODS.get(method, method)
    if method == "fixed":
        return method, 0.
    if method not in ("fd", "gauss", "mp", "mp2", "mv"):
        raise ValueError("Use fixed, fd, gauss, mp, mp2 or mv smearing")
    if "smearing_sigma_temp" in inp and "smearing_sigma" in inp:
        raise ValueError("Specify only one of smearing_sigma and smearing_sigma_temp")
    width = (3.166815e-6*float(inp["smearing_sigma_temp"]) if "smearing_sigma_temp" in inp
             else float(inp.get("smearing_sigma", .015)))
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Smearing needs a finite positive width in Ry")
    return method, width


def _profile(x, method):
    """Return ABACUS wgauss and w1gauss for x = (mu - epsilon)/width."""
    if method == "fd":
        f = expit(x)
        return f, xlogy(f, f) + xlogy(1-f, 1-f)
    if method == "mv":
        y = x - 1/np.sqrt(2.)
        b = np.exp(-y*y)/np.sqrt(2*np.pi)
        return .5*erfc(-y) + b, y*b
    g = np.exp(-x*x)/np.sqrt(np.pi)
    f = .5*erfc(-x)
    if method == "gauss":
        return f, -.5*g
    # First and second order Methfessel-Paxton. Negative tails are intentional.
    f += .5*x*g
    correction = (.5*x*x-.25)*g
    if method == "mp2":
        f += (.375-.25*x*x)*x*g
        correction += (-.25*x**4+.25*x*x+1/16)*g
    elif method != "mp":
        raise ValueError(f"Unknown smearing method {method}")
    return f, correction


def occupations(e, weights, ne, method, width, *, degeneracy=2):
    """Solve one electron-number constraint over the k points and optional spin axis."""
    if not np.isfinite(e).all():
        raise ValueError("Expected finite band energies")
    wk = np.asarray(weights)[:, None]
    if method == "fixed":
        n = int(ne/degeneracy)
        if n*degeneracy != ne or not 0 <= n <= e.shape[-1] or e.ndim != 2:
            raise ValueError("Fixed occupations need an integer occupied band count per channel")
        occ = np.zeros_like(e)
        occ[:, :n] = degeneracy
        return occ, e[:, n-1].max() if n else -np.inf, 0.
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Smearing needs positive width")
    capacity = degeneracy*e.size/e.shape[-2]
    if ne == 0:
        return np.zeros_like(e), -np.inf, 0.
    if not 0 < ne < capacity:
        raise ValueError("Smearing requires electrons and empty bands. Increase nbands")
    # Work relative to the bottom of the spectrum. Bisection also brackets the
    # sign change of non-monotone MP/cold profiles without inverting their slope.
    reference = e.min()
    shifted = e-reference
    lo, hi = -64*width, shifted.max()+64*width
    for _ in range(128):
        mid = (lo+hi)/2
        f, correction = _profile((mid-shifted)/width, method)
        diff = degeneracy*np.sum(wk*f)-ne
        if abs(diff) <= 2e-13*max(1, ne):
            return degeneracy*f, mid+reference, width*degeneracy*np.sum(wk*correction)
        if diff < 0:
            lo = mid
        else:
            hi = mid
    raise RuntimeError("Cannot resolve the Fermi energy. Check the smearing width and band count")


def fill_bands(g, eig):
    """Common chemical potential, or two number constraints for fixed magnetization."""
    if g.smearing != "fixed" and not g.nupdown:
        return occupations(eig, g.weights, g.ne, g.smearing, g.width, degeneracy=g.degeneracy)
    occ, mu, corrections = zip(*(occupations(e, g.weights, n, g.smearing, g.width,
                                             degeneracy=g.degeneracy)
                                  for e, n in zip(eig, g.populations)))
    return np.stack(occ), np.asarray(mu) if g.nupdown else max(mu), sum(corrections)


def check_gap(g, eig):
    if g.smearing != "fixed":
        return
    valence, conduction = [], []
    for e, n in zip(eig, g.populations):
        i = int(n)//g.degeneracy
        valence.append(e[:, i-1].max() if i else -np.inf)
        conduction.append(e[:, i].min() if i < e.shape[-1] else np.inf)
    gap = (min(np.subtract(conduction, valence)) if g.nupdown
           else min(conduction)-max(valence))
    if gap <= 1e-9:
        raise ValueError("The converged bands have no insulating gap for fixed occupations")
