"""Full 3-cell finite-displacement check of the GW–BSE quadratic STE on H2."""
from pathlib import Path

import numpy as np

from dft import run_scf
from dfpt.ground import GroundState
from dfpt.run import calculate
from dfpt.second_order import FiniteDisplacements, calculate as two_phonon
from lr.bse import GWScreening
from lr.excitons import ExcitonSector
from ste import displacements_bohr, from_dfpt


def check(roots, data, second, direct, gw):
    model = from_dfpt(roots, reversed(data), second_order=second, screening=gw, skip_imaginary=True)
    np.testing.assert_allclose(direct.coupling_ry, model.coupling_ry, atol=1e-12, rtol=0)
    np.testing.assert_allclose(direct.quadratic_ry, model.quadratic_ry, atol=1e-10, rtol=0)
    s = model.solve(tol=1e-11)
    np.testing.assert_allclose(direct.solve(tol=1e-11).energy_ry, s.energy_ry, atol=1e-10, rtol=0)
    print("Iterations, residual (Ry)", s.iterations, s.residual_ry)
    print("Total, formation, distortion, emission (Ry)",
          s.energy_ry, s.formation_ry, s.distortion_ry, s.emission_ry)
    np.testing.assert_allclose(s.energy_ry, 1.41233600, atol=5e-5, rtol=0)
    cells = np.arange(3)[:, None]*np.array([[1, 0, 0]])
    # Map the two-phonon data to the primitive k grid independently of STE.
    order = [1, 2, 0]
    np.testing.assert_allclose(second["q"][order], model.q, atol=1e-10)
    d2 = second["D2_Ry_per_bohr2"][order][:, order]

    # Build the equilibrium three-cell density vertices in the folded KS
    # frame. Rotate both orbital indices directly at each displacement.
    vertex = np.zeros((3, gw.naux, 6, 6), complex)
    for k, l in np.ndindex(3, 3):
        vertex[gw.transfer[k, l], :, 2*k:2*k+2, 2*l:2*l+2] = gw.products[k, l].transpose(2, 0, 1)/np.sqrt(3)

    def kernel(rotation):
        b = rotation.conj().T @ vertex @ rotation
        h, e = b[:, :, ::2, ::2], b[:, :, 1::2, 1::2]
        t = b[:, :, ::2, 1::2].reshape(3, gw.naux, 9)
        direct = np.einsum("qpij,qpr,qrab->iajb", h.conj(), gw.wq, e).reshape(9, 9)
        exchange = np.einsum("qpi,qpr,qrj->ij", t.conj(), gw.vq, t)
        return 2*(2*exchange-direct)

    # The solution may preserve translation symmetry. Also probe all finite-q
    # components with a real trial distortion in the retained phonon space.
    rng = np.random.default_rng(237)
    phase = np.exp(-2j*np.pi*model.q @ cells.T)
    cart = phase @ rng.normal(size=s.b.shape)/3
    trial = np.einsum("qiv,qi->qv", model.eigenvectors.conj(), cart)
    trial[model.phonon_ry == 0] = 0
    for b in (s.b, trial):
        u = displacements_bohr(model, b, cells).reshape(3, 6)
        x = phase @ u / 3
        elastic = 1.5*sum(np.vdot(y, d["phi_used_Ry_per_bohr2"] @ y).real for y, d in zip(x, data))
        # One valence and one conduction band. Use the full (hole k, electron K)
        # basis, with no phonon-mode projection in this reference calculation.
        v = np.zeros((3, 3, 2, 2), complex)
        h = np.zeros_like(v)
        k = np.arange(3)
        pairs = np.zeros((3, 3, 3, 3), complex)
        for i, r in enumerate(roots):
            pairs[i][:, k, r.partner] = r.channels[0][-1][:, :, 0, 0]
            d1 = data[i]["D_Ry_per_bohr"].reshape(6, 3, 2, 2)
            v[r.partner, k] += np.einsum("a,akmn->kmn", x[i], d1)
            for j in range(3):
                h[(k+i+j) % 3, k] += .5*np.einsum("a,b,abkmn->kmn", x[i], x[j], d2[i, j])
        # Three occupied and three empty bands of the folded, fixed-AO
        # Hamiltonian. Differentiate separately aligned spectral subspaces.
        e = roots[0].g.e

        def separated(t):
            a = (t*v+t*t*h).transpose(0, 2, 1, 3).reshape(6, 6)
            energies, coeff = np.linalg.eigh(np.diag(e.ravel())+a)
            rotation = np.empty_like(coeff)
            gates = np.zeros_like(v)
            for leg, block in enumerate((slice(3), slice(3, 6))):
                l, _, r = np.linalg.svd(coeff[leg::2, block].conj().T)
                w = l @ r
                rotation[:, leg::2] = coeff[:, block] @ w
                gates[:, :, leg, leg] = w.conj().T @ (energies[block, None]*w)-np.diag(e[:, leg])
            gap = np.kron(np.eye(3), gates[:, :, 1, 1]) - np.kron(gates[:, :, 0, 0].T, np.eye(3))
            return gap + kernel(rotation)

        equilibrium = separated(0.)

        def through_second_order(step):
            p, m = separated(step), separated(-step)
            return (p-m)/(2*step) + (p+m-2*equilibrium)/(2*step**2)

        op = (4*through_second_order(.001)-through_second_order(.002))/3
        X = pairs.reshape(9, 9)
        H = np.diag(model.energies_ry.ravel()) + X.conj() @ op @ X.T
        ground, excited = model.energy_surface(b, [1.], nroots=9)
        np.testing.assert_allclose(ground, elastic, atol=1e-10)
        np.testing.assert_allclose(excited[0], np.linalg.eigvalsh(H)+elastic, atol=1e-8, rtol=0)


def main():
    case = Path(__file__).resolve().parents[2]/"lr-mbpt/examples/bse_h2"
    state = run_scf(case, project_vxc=True)
    gw = GWScreening(state)
    qp = gw.g0w0()["qp"]
    roots = [ExcitonSector.from_bse(gw.g, result, 3)
             for result in gw.solve_many(qp, gw.g.k, tda=True)]
    ground = GroundState.from_scf(state)
    data = [calculate(ground, q) for q in ground.k]
    fd = FiniteDisplacements(ground, ground.k[[1, 2, 0]], step=.003)
    direct = from_dfpt(roots, iter(data), second_order=fd, screening=gw, skip_imaginary=True)
    print("Direct projection SCFs", fd.scf_count, flush=True)
    second = two_phonon(ground, [data[2], data[0], data[1]], step=.003)
    assert second["scf_count"] == fd.scf_count == 217
    check(roots, data, second, direct, gw)


if __name__ == "__main__":
    main()
