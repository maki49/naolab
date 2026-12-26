"""Position integrals with the reference bra in cell zero, in Bohr."""
import numpy as np

from periodic.images import image_displacements


class PositionIntegrals:
    """Tabulate the two bra-centred first moments once per TwoCenter radial mesh."""
    def __init__(self, tables):
        self.tables = tables

    @property
    def orbital(self):
        return self.tables._integral("r", self.tables.basis, with_first_moment=True)

    @property
    def projector(self):
        return self.tables._integral("r_beta", self.tables.beta, with_first_moment=True)

    def pairs(self, lattice, sites, species, *, projectors=False, rank=0, size=1):
        """Yield i, j, image shifts, overlaps and Cartesian moments, batched over ket images."""
        t = self.tables
        moment = self.projector if projectors else self.orbital
        ket_basis = t.beta if projectors else t.basis
        kets = t.projector_channels if projectors else t.orbitals
        sites = np.asarray(sites)
        for j, jt in enumerate(species):
            # The commutator multiplies two AO-projector matrices. Keep
            # every AO row for a given projector centre on the same rank.
            if projectors and j % size != rank:
                continue
            ket = kets[jt]
            if not len(ket):
                continue
            for i, it in enumerate(species):
                if not projectors and (i*len(species)+j) % size != rank:
                    continue
                reach = t.basis.rcut_max(it) + ket_basis.rcut_max(jt)
                shifts, dr = image_displacements(lattice, sites[j] - sites[i], reach)
                if not len(shifts):
                    continue
                s, local = moment.first_moment_batch(t.orbitals[it], ket, dr)
                x = np.moveaxis(local, -1, 1) + sites[i, :, None, None]*s[:, None]
                yield i, j, shifts, s, x


def position_blocks(tables, lattice, sites, species, *, projectors=False, rank=0, size=1):
    """Return local (i,j,R) -> <phi_i,0|r|ket_j,R>, shape (3,ni,nj), for AOs or UPF projectors."""
    result = {}
    for i, j, shifts, _, x in tables.position.pairs(lattice, sites, species, projectors=projectors,
                                                  rank=rank, size=size):
        for shift, block in zip(shifts, x):
            result[i, j, tuple(shift)] = block
    return result
