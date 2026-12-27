"""Compare every two-phonon transfer to a collective supercell displacement."""
import argparse

import numpy as np

from dfpt.ground import GroundState
from dfpt.second_order import FiniteDisplacements


def check(ground, second, responses, h=.002):
    # Use the full transported SCF as an independent reference for post-correction.
    pulay = str(second.get("vertex", "fixed")) != "fixed"
    fd = FiniteDisplacements(ground, second["q"], vertex="transport" if pulay else "fixed")
    n = len(fd.q)
    d2, d1 = second["D2_Ry_per_bohr2"], second["D_fd_Ry_per_bohr"]
    np.testing.assert_allclose([d["q"] for d in responses], fd.q, atol=1e-10)
    key = "D_pulay_Ry_per_bohr" if pulay else "D_Ry_per_bohr"
    ref = np.stack([d[key] for d in responses]).reshape(d1.shape)
    print("Max |D_fd - D_DFPT| (Ry/Bohr)", np.max(abs(d1-ref)))

    u = np.random.default_rng(129).normal(size=fd.sites.shape)
    u /= np.max(abs(u))
    expected = (fd.potential_change(h*u) + fd.potential_change(-h*u))/(n*h**2)
    amplitudes = fd.phase.conj() @ u.reshape(n, -1)/n
    predicted = np.zeros_like(expected)
    gamma = np.argmin(np.linalg.norm(fd.q-np.rint(fd.q), axis=1))
    minus = np.argmax(fd.plus == gamma, axis=1)
    for i, j in np.ndindex(n, n):
        t = fd.plus[i, j]
        predicted[t] += np.einsum("a,b,ab...->...", amplitudes[i], amplitudes[j], d2[i, j])
        np.testing.assert_allclose(d2[i, j], d2[j, i].swapaxes(0, 1), atol=1e-10)
        reverse = d2[minus[i], minus[j]].take(fd.partner[t], axis=-3).swapaxes(-2, -1)
        np.testing.assert_allclose(d2[i, j], reverse.conj(), atol=1e-8)
    print("Max directional Hessian error (Ry/Bohr²)", np.max(abs(predicted-expected)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scf")
    parser.add_argument("second")
    parser.add_argument("responses", nargs="+", help="DFPT NPZs in the same q order as second")
    args = parser.parse_args()
    with np.load(args.scf) as state:
        ground = GroundState.from_scf(state)
    responses = []
    for path in args.responses:
        with np.load(path) as data:
            responses.append(dict(data))
    with np.load(args.second) as second:
        check(ground, second, responses)


if __name__ == "__main__":
    main()
