"""Solve a scalar or collinear LCAO ground state from an ABACUS input directory."""
import argparse
from pathlib import Path

from abacus_io import save_result
from lr.parallel import get_comm
from . import run_scf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="directory containing INPUT, STRU and KPT")
    parser.add_argument("--output", type=Path, default=Path("scf.npz"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Gint device")
    parser.add_argument("--libxc", type=Path)
    args = parser.parse_args()
    comm = get_comm()
    result = run_scf(args.case, comm=comm, device=args.device, libxc=args.libxc, verbose=True)
    if not comm.rank:
        save_result(args.output, result)
        print("Converged" if result["converged"] else "Unconverged", args.output)
    if not result["converged"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
