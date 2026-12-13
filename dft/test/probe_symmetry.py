"""Compare full-mesh and star-weighted Si densities at the same converged potential."""
import numpy as np
from pyabacus.ModuleGint import GridIntegrator
import spglib

from abacus_io import load_orbitals
from ao import density, pack_density
from dft import run_scf
from dft.src.inputs import System
from dft.test.verify_scf import ROOT


def match(points, mesh):
    delta = points[:, None, :] - mesh
    distances = np.linalg.norm(delta-np.rint(delta), axis=-1)
    if distances.min(axis=1).max() < 1e-8:
        return distances.argmin(axis=1)
    return None


def main():
    case = ROOT/"dft/examples/si"
    g = System(case)
    state = run_scf(case)
    if not state["converged"]:
        raise RuntimeError("Full-mesh Si did not converge")
    cell = g.lattice, g.sites @ np.linalg.inv(g.lattice), g.species
    mapping, addresses = spglib.get_ir_reciprocal_mesh([2]*3, cell, is_shift=[1]*3)
    reps, counts = np.unique(mapping, return_counts=True)
    selected = match((addresses[reps]+.5)/2, g.k)
    if selected is None:
        raise ValueError("Expected the example's shifted 2x2x2 mesh")

    grid = GridIntegrator(g.lattice, g.sites, g.species, load_orbitals(g.orbitals), g.mesh)
    c = state["coefficients"][selected, :, :g.ne//2]
    dm = 2*(counts/len(g.k))[:, None, None]*(c @ c.conj().swapaxes(-2, -1))
    packed = pack_density(grid, dm, kpoints=g.k[selected])
    rho = density(grid, packed, packed=True, symmetric=True)
    rho *= g.ne/(rho.sum()*grid.grid_weight)

    # Check that each retained operation permutes both grids before averaging.
    sym = spglib.get_symmetry(cell)
    x = np.indices(g.mesh).reshape(3, -1).T / g.mesh
    stars = [set() for _ in reps]
    images = []
    for rotation, translation in zip(sym["rotations"], sym["translations"]):
        perm = match(g.k @ np.linalg.inv(rotation), g.k)
        if perm is None:
            continue
        y = (x @ rotation.T + translation)*g.mesh
        np.testing.assert_allclose(y, np.rint(y), atol=1e-10, rtol=0)
        index = np.rint(y).astype(int) % g.mesh
        images.append(rho[tuple(index.T)].reshape(g.mesh))
        for star, i in zip(stars, selected):
            star.add(perm[i])
    np.testing.assert_array_equal(list(map(len, stars)), counts)
    np.testing.assert_array_equal(sorted(set.union(*stars)), np.arange(len(g.k)))

    def error(field):
        return np.abs(field-state["density"]).sum()*grid.grid_weight/g.ne
    restored = error(np.mean(images, axis=0))
    print(f"{len(g.k)} k points -> stars {counts.tolist()}, "
          f"{len(images)}/{len(sym['rotations'])} mesh-preserving operations")
    print(f"Normalized L1 error: weights alone {error(rho):.6g}, restored {restored:.6g}")
    if restored > 1e-9:
        raise AssertionError("Star-averaged density disagrees with the full mesh")


if __name__ == "__main__":
    main()
