"""Checkpoints of electronic finite differences, before phonon or exciton projection."""
import hashlib
from pathlib import Path
import warnings
from zipfile import BadZipFile
import zlib

import numpy as np

from abacus_io import save_result
from linalg.parallel import get_comm, root_call
from periodic.mesh import same_q


def _fingerprint(plan, step, controls):
    """Identify the electronic problem and gauge independently of the transfer order."""
    g = plan.cell.g
    digest = hashlib.sha256(b"naolab-displacements-v1")

    def add(value):
        a = np.ascontiguousarray(value)
        digest.update(f"{a.dtype.str}:{a.shape}:".encode())
        digest.update(a.view(np.uint8))

    # A larger iteration cap leaves previously converged samples valid.
    for key, value in sorted(controls.items()):
        if key != "scf_nmax":
            add(f"{key}={value}")
    # The supercell determines the full Gamma-centred transfer mesh. Individual
    # files can use different orders and reciprocal images of its points.
    for value in (step, g.low_rank_exchange, str(g.libxc), g.lattice, g.sites, g.species,
                  g.k, g.weights, g.e, g.c, plan.cell.repeat):
        add(value)
    # The ordered space operations determine which signs are reconstructed.
    for op in plan.ops:
        for value in (op.w, op.perm, op.shift):
            add(value)
    for path in (*g.upf, *g.orbitals, *(g.auxiliary if g.alpha else ())):
        digest.update(hashlib.sha256(Path(path).read_bytes()).digest())
    return digest.hexdigest()


class DisplacementCache:
    """Only rank zero touches the files. A hit or miss is collective like the SCF."""
    def __init__(self, directory, plan, step, controls, *, transport=False):
        self.comm = get_comm()
        self.q = plan.q
        cell, g = plan.cell, plan.cell.g
        self.shape = (len(self.q), *g.e.shape, g.e.shape[-1])
        if transport:
            # The folded matrix already contains Fock exchange. Keep fixed
            # cache fingerprints unchanged, including for post-correction.
            controls = dict(controls, vertex="transport-v1")
            self.reference = {"transport": self.shape}
        else:
            self.reference = {"local": (len(self.q), g.nchannels, int(np.prod(g.mesh)))}
        if g.alpha and not transport:
            n = len(self.q)*len(g.ints.atoms)
            self.reference["exchange"] = (len(cell.super_k), n, n)

        def prepare():
            path = Path(directory)/_fingerprint(plan, step, controls)
            path.mkdir(parents=True, exist_ok=True)
            return path

        self.path = root_call(self.comm, prepare)

    def _read(self, name, decode):
        path = self.path/name

        def read():
            try:
                archive = np.load(path, allow_pickle=False)
                if not isinstance(archive, np.lib.npyio.NpzFile):
                    raise ValueError("expected an NPZ checkpoint")
                with archive as data:
                    if str(data["key"]) != f"{self.path.name}/{name}":
                        raise ValueError("wrong displacement or ground state")
                    return decode(data)
            except FileNotFoundError:
                return None
            except (BadZipFile, EOFError, KeyError, ValueError, zlib.error) as exc:
                warnings.warn(f"Recomputing invalid displacement cache {path}: {exc}", RuntimeWarning)
                return None

        return root_call(self.comm, read, buffers=True)

    def _write(self, name, **values):
        def write():
            if not all(np.isfinite(v).all() for v in values.values()):
                raise ValueError(f"Non-finite electronic response in {name}")
            save_result(self.path/name, dict(key=f"{self.path.name}/{name}", **values))

        root_call(self.comm, write)

    def load_reference(self):
        def decode(data):
            values = {key: data[key] for key in self.reference}
            for key, a in values.items():
                if a.shape != self.reference[key] or a.dtype.kind not in "fc" or not np.isfinite(a).all():
                    raise ValueError(f"invalid equilibrium {key}")
            # Transported references already carry a total transfer axis.
            if "transport" in values:
                match = same_q(self.q[:, None], data["q"], tol=1.e-12)
                if not np.all(match.sum(axis=1) == 1):
                    raise ValueError("wrong momentum mesh")
                return values["transport"][match.argmax(axis=1)], None
            return values["local"], values.get("exchange")

        return self._read("equilibrium.npz", decode)

    def save_reference(self, local, exchange):
        if "transport" in self.reference:
            self._write("equilibrium.npz", transport=local, q=self.q)
            return
        values = dict(local=local)
        if exchange is not None:
            values["exchange"] = exchange
        self._write("equilibrium.npz", **values)

    @staticmethod
    def _name(stencil):
        r, i, j = stencil.pair
        return f"r{r}-i{i}-j{j}.npz"

    def load_group(self, stencil):
        """Restore the unscaled signed sums in the caller's transfer order."""
        def decode(data):
            done = data["completed"]
            signs = [s for s, _ in stencil.samples]
            if (done.ndim or done.dtype.kind not in "iu" or not 0 < done <= len(signs)
                    or not np.array_equal(data["signs"], signs)):
                raise ValueError("inconsistent displacement signs")
            q = data["q"]
            order = None
            if not np.array_equal(q, self.q):
                if q.shape != self.q.shape or q.dtype.kind not in "fiu":
                    raise ValueError("wrong momentum mesh")
                match = same_q(self.q[:, None], q, tol=1.e-12)
                if not np.all(match.sum(axis=1) == 1):
                    raise ValueError("wrong momentum mesh")
                order = match.argmax(axis=1)

            def block(key):
                a = data[key]
                if a.shape != self.shape or a.dtype != complex or not np.isfinite(a).all():
                    raise ValueError(f"invalid {key}")
                return a if order is None else a[order]

            r, i, j = stencil.pair
            return int(done), block("second_sum"), block("first_sum") if r == 0 and i == j else None

        return self._read(self._name(stencil), decode)

    def save_group(self, stencil, completed, second, first):
        values = dict(q=self.q, signs=[s for s, _ in stencil.samples], completed=completed, second_sum=second)
        if first is not None:
            values["first_sum"] = first
        self._write(self._name(stencil), **values)
