"""Linear-response TDDFT and GW-BSE with shared orbitals and exciton states."""
from pathlib import Path

_directory = Path(__file__).parent
__path__.extend(str(_directory / name) for name in ("src", "test"))

# unittest also walks the physical directory. Discover tests once, via the lr package.
if __name__ == "lr-mbpt":
    def load_tests(loader, tests, pattern):
        return tests
