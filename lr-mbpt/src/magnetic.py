"""Collinear spin-conserving transition spaces and their magnetic little groups."""
from dataclasses import replace

import numpy as np

from linalg.parallel import root_call
from symbasis.magnetic import collinear_little_group
from symbasis.pairs import TransitionMap
from symbasis.sewing import PairSymmetry, band_sewing


class MagneticSymmetry:
    """Sew spins together exactly when an operation exchanges their labels."""

    def __init__(self, g, space, q, partner):
        self.q = q
        self.reference, self.operations, self.anti = collinear_little_group(g, q, space.counts)
        self.irreps = self.reference.matrices
        swap = any(op.flip for op in self.operations) or (self.anti is not None and self.anti.flip)
        if swap and (len(space.blocks) != 2 or space.windows[0][1:] != space.windows[1][1:]):
            raise ValueError("Spin exchange requires equal occupied and virtual windows")
        groups = [space.blocks] if swap else [(b,) for b in space.blocks]
        self.parts, self.conjugate = [], []
        for blocks in groups:
            rows = slice(blocks[0].rows.start, blocks[-1].rows.stop)
            self.parts.append((rows, self._sew(g, blocks, partner, self.operations)))
            if self.anti is not None:
                self.conjugate.append((rows, self._sew(g, blocks, partner, [self.anti])))
        self.multiplicities = sum(part.multiplicities for _, part in self.parts)

    def _sew(self, g, blocks, partner, operations):
        # Treat (spin, k) as one star index. For inequivalent channels the
        # two spaces may have different numbers of holes and electrons.
        ns = len(blocks)
        nk, no, nv = blocks[0].shape
        c, e = [], []
        for b in blocks:
            bands = slice(b.occ.start, b.virt.stop)
            c.append(g.c[b.spin, ..., bands])
            e.append(g.e[b.spin, ..., bands])

        def stack(k, flip):
            spins = range(ns-1, -1, -1) if flip else range(ns)
            return np.concatenate([s*nk+k for s in spins])

        ops = tuple(replace(op, targets=stack(op.targets, op.flip)) for op in operations)
        targets = stack(partner, False)
        holes, electrons = band_sewing(ops, targets, np.tile(g.k, (ns, 1)), np.concatenate(c),
                                        np.tile(g.s, (ns, 1, 1)), np.concatenate(e),
                                        slice(0, no), slice(no, no+nv))
        return PairSymmetry(self.reference, ops, self.q, targets, holes, electrons)

    def transform(self, index, vectors):
        return np.concatenate([part.transform(index, vectors[sl]) for sl, part in self.parts])

    def anti_transform(self, vectors):
        """One antilinear generator suffices together with all linear operations."""
        if self.anti is None:
            raise ValueError("No antiunitary operation preserves this q")
        return np.concatenate([part.transform(0, vectors[sl]) for sl, part in self.conjugate])

    def representatives(self, blocks):
        """Find conjugate irrep pairs by transporting one normalized column per irrep."""
        keep, pairs, covered = [], {}, set()
        for block in blocks:
            if block.label in covered:
                continue
            keep.append(block)
            unit = np.zeros(block.size)
            unit[0] = 1.
            probe = self.anti_transform(block.expand(unit)[:, None])[:, 0]
            # Antiunitarity preserves both dimension and multiplicity. A
            # single transported vector lies entirely in its partner space.
            for other in blocks:
                if other.size != block.size or other.dimension != block.dimension:
                    continue
                weight = sum(np.linalg.norm(other.project(probe, p))**2 for p in range(other.dimension))
                if abs(weight-1.) < 1.e-5:
                    if block.label != other.label:
                        pairs[block.label] = other.label
                        covered.add(other.label)
                    break
            else:
                raise ValueError("No antiunitary partner for the magnetic transition window")
        return keep, pairs


class MagneticBlock:
    """Direct sum of multiplicity spaces. Hartree and XC still couple the spins."""

    def __init__(self, sector, label):
        self.sector, self.label = sector, label
        self.irrep = sector.symmetry.irreps[label]
        self.dimension = self.irrep.shape[-1]
        self.parts = []
        self.size = 0
        gaps = []
        for rows, part in sector.symmetry.parts:
            if not part.multiplicities[label]:
                continue
            mapping = TransitionMap(part, label, collect=lambda f: root_call(sector.g.comm, f))
            cols = slice(self.size, self.size+mapping.size)
            self.size = cols.stop
            self.parts.append((rows, cols, mapping))
            gaps.append(mapping.reduced_diagonal(sector.gaps.ravel()[rows].reshape(part.shape)))
        if not self.size:
            raise ValueError("Empty magnetic irrep")
        self.gaps = np.concatenate(gaps)

    def partners(self, z):
        x = np.zeros((self.sector.gaps.size, self.dimension), complex)
        for rows, cols, mapping in self.parts:
            x[rows] = mapping.partners(z[cols])
        return x

    def expand(self, z, partner=0):
        x = np.zeros(self.sector.gaps.size, complex)
        for rows, cols, mapping in self.parts:
            x[rows] = mapping.expand(z[cols], partner)
        return x

    def project(self, vector, partner=0):
        return np.concatenate([mapping.project(vector[rows], partner) for rows, _, mapping in self.parts])

    def apply(self, z):
        return self.project(self.sector.apply(self.expand(z)))


def real_roots(values, vectors, tol):
    """Real orthonormal basis of each degenerate Gamma eigenspace, including conjugate pairs."""
    out = np.empty(vectors.shape, float)
    for j in np.split(np.arange(len(values)), np.flatnonzero(np.diff(values) > max(10*tol, 1.e-9))+1):
        x = vectors[:, j]
        u, s, _ = np.linalg.svd(np.column_stack((x.real, x.imag)), full_matrices=False)
        if np.count_nonzero(s > 1.e-6) != len(j):
            raise ValueError("Gamma multiplet is not closed under conjugation")
        out[:, j] = u[:, :len(j)]
    return out
