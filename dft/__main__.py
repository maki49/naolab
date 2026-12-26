"""Solve an LCAO ground state from an ABACUS input directory."""
import argparse
from pathlib import Path

from abacus_io import save_result
from linalg.parallel import get_comm
from ri.options import add_low_rank_argument
from symbasis.options import add_integral_arguments
from . import run_scf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="directory containing INPUT, STRU and KPT")
    parser.add_argument("--output", type=Path, default=Path("scf.npz"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Gint device")
    parser.add_argument("--libxc", type=Path)
    parser.add_argument("--exx-backend", choices=("libri", "gdla"), default="libri")
    parser.add_argument("--symmetry", type=int, choices=(-1, 0, 1), help="override symmetry in INPUT")
    parser.add_argument("--symmetry-basis", action="store_true",
                        help="Solve scalar KS blocks in a symmetry-adapted AO basis")
    add_integral_arguments(parser)
    add_low_rank_argument(parser)
    parser.add_argument("--exx-symmetry-realspace", action=argparse.BooleanOptionalAction,
                        help="select symmetry-inequivalent native exchange blocks")
    parser.add_argument("--forces", action=argparse.BooleanOptionalAction, help="override cal_force in INPUT")
    args = parser.parse_args()
    comm = get_comm()
    result = run_scf(args.case, comm=comm, device=args.device, libxc=args.libxc, verbose=True,
                     forces=args.forces, exx_backend=args.exx_backend, symmetry=args.symmetry,
                     low_rank_exchange=args.low_rank_exchange, exx_symmetry_realspace=args.exx_symmetry_realspace,
                     symmetry_basis=args.symmetry_basis,
                     symmetry_grid=args.symmetry_grid, symmetry_exchange=args.symmetry_exchange,
                     symmetry_memory_mib=args.symmetry_memory_mib)
    if not comm.rank:
        save_result(args.output, result)
        print("Converged" if result["converged"] else "Unconverged", args.output)
        if "forces_Ry_per_bohr" in result:
            print("Atomic forces (Ry/Bohr)")
            for symbol, vector in zip(result["symbols"], result["forces_Ry_per_bohr"]):
                print(f"{symbol:4}", *(f"{x:16.10f}" for x in vector))
    if not result["converged"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
