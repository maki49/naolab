"""Reciprocal fractional coordinates, product meshes and supercell folding."""
import argparse
from fractions import Fraction

import numpy as np


def reduced_coordinate(value):
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError("Use a decimal or a fraction such as 1/3") from exc


def same_q(a, b, *, tol=3e-8):
    """Compare crystal momenta modulo reciprocal lattice vectors."""
    delta = np.asarray(a) - b
    return np.max(abs(delta - np.rint(delta)), axis=-1) < tol


def k_partners(points, weights, q):
    """Return the index of k + q modulo G for each k, preserving quadrature weights."""
    weights = np.asarray(weights)
    result = []
    for k in points:
        hits = np.flatnonzero(same_q(points - k, q))
        if len(hits) != 1:
            raise ValueError(f"The k mesh must contain exactly one partner for k+q={k+q}")
        result.append(hits[0])
    result = np.asarray(result)
    if len(set(result)) != len(points) or not np.allclose(weights, weights[result], atol=1e-10, rtol=0):
        raise ValueError("Translation by q must permute equally weighted k points")
    return result


def product_mesh(points, weights, *, allow_shift=True):
    """Return mesh dimensions and half-step shifts, independent of point order."""
    axes = np.sort(np.mod(points+1e-8, 1.), axis=0)
    repeat = 1+np.count_nonzero(np.diff(axes, axis=0) > 3e-8, axis=0)
    scaled = points*repeat
    shift = np.rint(2*scaled[0]).astype(int) % 2
    index = np.rint(scaled-.5*shift).astype(int)
    if ((not allow_shift and np.any(shift)) or np.prod(repeat) != len(points)
            or len(np.unique(index % repeat, axis=0)) != len(points)
            or np.max(abs(scaled-.5*shift-index)/repeat) > 1e-8
            or not np.allclose(weights, 1/len(points), atol=1e-10, rtol=0)):
        kind = "Gamma-centered or half-shifted" if allow_shift else "Gamma-centered"
        raise ValueError(f"Expected a full, uniformly weighted {kind} product k mesh")
    return repeat, shift


def bvk_mesh(points, weights):
    repeat, _ = product_mesh(points, weights, allow_shift=False)
    return repeat


def fft_indices(points, period):
    """Map commensurate fractional momenta to the three axes of a periodic FFT array."""
    return tuple((np.rint(points*period).astype(int) % period).T)


def folded_kpoints(kpoints, repeat):
    """Supercell k representatives and the primitive-to-supercell index map."""
    reps, group = [], []
    for point in kpoints * repeat:
        for i, representative in enumerate(reps):
            if same_q(point, representative, tol=5e-8):
                break
        else:
            i = len(reps)
            reps.append(point-np.rint(point))
        group.append(i)
    return np.array(reps), np.asarray(group)
