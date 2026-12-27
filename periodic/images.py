"""Real-space lattice images and cell phases for localized orbitals."""
import numpy as np


def image_displacements(lattice, delta, reach):
    """Return integer shifts R and displacements delta + R @ lattice within reach."""
    inverse = np.linalg.inv(lattice)
    frac = delta @ inverse
    ext = reach * np.linalg.norm(inverse, axis=0)
    lo = np.ceil(-frac - ext - 1e-12).astype(int)
    hi = np.floor(-frac + ext + 1e-12).astype(int)
    axes = [np.arange(a, b+1) for a, b in zip(lo, hi)]
    shifts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    r = delta + shifts @ lattice
    inside = np.linalg.norm(r, axis=1) <= reach
    return shifts[inside], r[inside]


def translations(lattice, delta, reach):
    shifts, displacements = image_displacements(lattice, delta, reach)
    for shift, r in zip(shifts, displacements):
        yield tuple(shift.tolist()), r


def image_phases(lattice, delta, reach, kpoints):
    shifts, displacements = image_displacements(lattice, delta, reach)
    if kpoints is None:  # Real Gamma fold
        return displacements, None
    return displacements, np.exp(2j*np.pi*(kpoints @ shifts.T))


def derivative_tiles(integrator, points, k, *, values=True):
    """Group translated copies by atom, retaining their physical cell labels."""
    if points is not None and not len(points):
        return
    phases = {}
    real = np.array_equal(2*k, np.rint(2*k))
    # Amortize tile setup on small cells without widening large AO panels.
    width = min(2048, max(512, (1 << 16)//integrator.nao))
    for part, samples in integrator.tiles(width, gradients=True, points=points):
        images = {}
        for image in samples:
            r = tuple(image.translation)
            if r not in phases:
                angle = 2*np.pi*(k @ r)
                phases[r] = np.cos(angle) if real else np.exp(1j*angle)
            phi = image.values if values else None
            _, copies = images.setdefault(image.atom, (image.orbitals, []))
            copies.append((phases[r], phi, image.gradients, r))
        if images:
            yield part, images
