"""Exact-exchange fractions shared by the SCF, response and RI fitting."""
import math
from typing import NamedTuple


# Libxc id, full-range coefficient, signed erfc coefficient, omega in inverse Bohr.
# The adjustable LC-wPBE form also supplies the generic rsh input.
RSH = {
    "rsh": (478, 1., -1., .4),
    "lc_wpbe": (478, 1., -1., .4),
    "lrc_wpbe": (473, 1., -1., .3),
    "lrc_wpbeh": (465, 1., -.8, .2),
    "cam_pbeh": (681, .2, .8, .7),
    "lc_pbe": (637, 1., -1., .33),
}
HYBRIDS = ("hf", "hse", "pbe0", *RSH)


class Hybrid(NamedTuple):
    name: str
    full: float
    erfc: float
    omega: float

    @property
    def scale(self):
        return max(abs(self.full), abs(self.erfc))

    @property
    def ri_kernel(self):
        """Normalize before fitting. Apply scale exactly once to matrices and forces."""
        if not self.full or not self.erfc:
            screened = self.erfc or self.name == "hse"
            return dict(kernel="hse" if screened else "hf", omega=self.omega if screened else 0.)
        return dict(kernel="rsh", omega=self.omega, fock_weight=self.full/self.scale,
                    erfc_weight=self.erfc/self.scale)

    @property
    def libxc(self):
        if self.name == "hse":
            return 428, (self.erfc, self.omega, self.omega)
        return RSH[self.name][0], ((self.omega,) if self.name == "lc_pbe" else
                                   (self.full, self.erfc, self.omega))


def hybrid(name, inp):
    """ABACUS uses full + erfc at short range and full at long range."""
    if name in RSH:
        _, a, b, w = RSH[name]
    elif name in HYBRIDS:
        a, b, w = (0., .25, .11) if name == "hse" else (1. if name == "hf" else .25, 0., .11)
    else:
        raise ValueError(f"Unknown hybrid {name}")
    h = Hybrid(name, float(inp.get("exx_fock_alpha", a)), float(inp.get("exx_erfc_alpha", b)),
               float(inp.get("exx_erfc_omega", w)))
    if not (0 <= h.full <= 1 and 0 <= h.full+h.erfc <= 1 and math.isfinite(h.omega)):
        raise ValueError("Require short- and long-range exchange fractions in [0,1] and finite omega")
    if (name in RSH or name == "hse") and h.omega <= 0:
        raise ValueError("Range separation requires positive exx_erfc_omega")
    if name == "lc_pbe" and (h.full, h.erfc) != (1., -1.):
        raise ValueError("LC-PBEOP only permits tuning omega. Use rsh to tune both fractions")
    if name == "hf" and h.full != 1:
        raise ValueError("HF requires full exchange")
    if (name in ("hf", "pbe0") and h.erfc) or (name == "hse" and h.full):
        raise ValueError("Use rsh to combine full-range and screened exchange")
    return h
