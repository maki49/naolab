"""Spatial reduction of a moving scalar TDA kernel in the supplied root gauge."""
from collections import defaultdict

import numpy as np
from scipy.linalg import polar

from periodic.mesh import same_q
from symbasis.group import displacement, image_q, permutation_pairs, scalar_operations
from symbasis.sewing import band_sewing


def _root_map(source, target, op, v, c):
    """Columns are transformed source roots expressed in the target frame."""
    x = source.channels[0][-1]
    y = target.channels[0][-1][:, op.targets]
    moved = v.conj() @ x @ c[source.partner].swapaxes(-1, -2)
    a, b = moved.reshape(len(x), -1), y.reshape(len(y), -1)
    rotation = polar(b.conj() @ a.T)[0]
    delta = target.energies_ry[:, None] - source.energies_ry
    if (np.linalg.norm(a-rotation.T @ b, axis=1).max() > 2.e-6
            or np.max(abs(rotation*delta)) > 2.e-6):
        raise ValueError("TDA roots are not closed under symmetry. Include complete multiplets.")
    return rotation


class KernelSymmetry:
    """Reduce fields on Q stars and direct terms on simultaneous (Q,k) pair orbits."""
    def __init__(self, basis):
        g, roots, q = basis.g, basis.roots, basis.q
        if g.nspin != 1 or roots[0].tda is None:
            raise ValueError("Kernel symmetry requires scalar finite-Q TDA roots")
        ops, destinations = [], []
        for op in scalar_operations(g):
            match = same_q(image_q(op, q.T).T[:, None], q)
            if np.all(match.sum(axis=1) == 1):
                ops.append(op)
                destinations.append(match.argmax(axis=1))
        self.targets = np.array(destinations)
        self.nk = len(g.k)
        self.joint = (self.targets[:, :, None]*self.nk
                      + np.array([op.targets for op in ops])[:, None]).reshape(len(ops), -1)
        # Sew individual bands on the common k mesh. The electron momentum
        # is mapped separately for each Q, including operations changing Q.
        _, occ, virt, _ = roots[0].channels[0]
        v, c = band_sewing(ops, np.arange(self.nk), g.k, g.c, g.s, g.e, occ, virt)
        self.rotations = np.array([
            [_root_map(root, roots[p[i]], op, vo, co) for i, root in enumerate(roots)]
            for op, p, vo, co in zip(ops, self.targets, v, c)])
        self.moves = np.array([[displacement(op, point) for point in q] for op in ops])
        self.transfer = np.array([same_q(point-q[:, None], q).argmax(axis=1) for point in q])

    def fields(self):
        """One target field per star, weighted before the group average."""
        for j, images in enumerate(self.targets.T):
            if images.min() == j:
                yield j, len(set(images))

    def pairs(self, comm):
        """Use one k,l representative for both Hermitian directions."""
        result = defaultdict(list)
        for index, (a, b, size, reverse) in enumerate(permutation_pairs(self.joint)):
            if index % comm.size == comm.rank:
                j, k = divmod(a, self.nk)
                i, l = divmod(b, self.nk)
                # If reversal is in the same orbit, each direction gets half.
                result[j, i].append((k, l, size if reverse else size/2))
        return result

    def restore(self, weighted):
        """Average after summing weighted k pairs. The displacement is a dual index."""
        result = np.zeros_like(weighted)
        for j, i in np.ndindex(weighted.shape[:2]):
            if not np.any(weighted[j, i]):
                continue
            q = self.transfer[j, i]
            ns = weighted.shape[-1]
            block = weighted[j, i].reshape(-1, ns, ns)
            for p, r, d in zip(self.targets, self.rotations, self.moves):
                moved = r[j] @ block @ r[i].conj().T
                out = result[p[j], p[i]]
                out += (d[q].conj() @ moved.reshape(len(moved), -1)).reshape(out.shape)
        return result/len(self.targets)

    def restore_hessian(self, weighted, plus):
        """Restore both dual displacement indices in the original root gauge."""
        result = np.zeros_like(weighted)
        n = len(self.transfer)
        for q, p, i in np.ndindex(n, n, n):
            block = weighted[q, p, :, :, i]
            if not block.any():
                continue
            j = plus[plus[i, q], p]
            for op, r, d in zip(self.targets, self.rotations, self.moves):
                moved = r[j] @ block @ r[i].conj().T
                moved = np.einsum("ai,bj,ijmn->abmn", d[q].conj(), d[p].conj(), moved, optimize=True)
                result[op[q], op[p], :, :, op[i]] += moved
        return result/len(self.targets)
