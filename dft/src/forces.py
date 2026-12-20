"""Stationary LCAO free-energy derivatives, in Ry/Bohr."""
from ao import fvl, two_center_force
from electrostatics import ion_force
from lr.parallel import root_call
from .density import total_charge, weighted_matrix


def ground_forces(orbitals, coeff, occ, eig, density, ionic, potential, vxc, core):
    """Use the final eigensystem and the same real-space P and fields as SCF.

    Gint returns the local slab contribution. The ionic and core objects
    each reduce their reciprocal-space force internally.
    """
    g = orbitals.g

    def geometry():
        w = sum(weighted_matrix(c, f*e, g.weights) for c, f, e in zip(coeff, occ, eig))
        force = two_center_force(orbitals.tables, g.lattice, g.sites, g.species, g.k, density.p, w)
        return force + ion_force(g.lattice, g.sites, g.charges)

    force = root_call(orbitals.comm, geometry)
    basis = sum(fvl(orbitals.grid, v, dm, packed=True) for v, dm in zip(potential, density.blocks))
    force += orbitals.domain.sum(basis) + ionic.force(total_charge(density.fields))
    if core is not None:
        force += core.force(g.sites, g.species, vxc[0] if g.spinor else vxc.mean(axis=0))
    return force
