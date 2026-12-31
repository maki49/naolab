"""RI integral settings from SCF inputs and low-rank exchange options."""


from xc.hybrids import RSH, hybrid


def pbe0_fraction(inp):
    """Use the resolved SCF fraction, including the zero-exchange limit."""
    if "exx_fock_alpha" not in inp:
        raise ValueError("PBE0 response requires the SCF exx_fock_alpha")
    alpha = float(inp["exx_fock_alpha"])
    if not 0 <= alpha <= 1 or float(inp.get("exx_erfc_alpha", 0.)):
        raise ValueError("PBE0 requires a full-range exchange fraction in [0,1] and no screened exchange")
    return alpha


def ri_options(inp, kernel, auxiliary):
    """Rebuild the unit-weight RI kernel from resolved SCF parameters."""
    if kernel in RSH:
        settings = hybrid(kernel, inp).ri_kernel
    else:
        settings = dict(kernel="hf" if kernel == "pbe0" else kernel,
                        omega=float(inp["exx_erfc_omega"]) if kernel == "hse" else 0.)
    return dict(**settings,
                singularity_correction=inp["exx_singularity_correction"], lcao_ecut=float(inp["lcao_ecut"]),
                lcao_dk=float(inp["lcao_dk"]), lcao_dr=float(inp["lcao_dr"]), lcao_rmax=float(inp["lcao_rmax"]),
                rmesh_times=float(inp["exx_ccp_rmesh_times"]), pca_threshold=float(inp["exx_pca_threshold"]),
                cs_inv_thr=float(inp["exx_cs_inv_thr"]), auxiliary_files=auxiliary)


MODES = ("off", "force", "all")


def check_mode(mode):
    if mode not in MODES:
        raise ValueError(f"Choose low_rank_exchange from {MODES}")
    return mode


def add_low_rank_argument(parser, *, forces=True):
    choices = MODES if forces else ("off", "all")
    description = "Use CPU RI contractions on density factors for exchange matrices"
    if forces:
        description += " and forces (force for forces only)"
    parser.add_argument("--low-rank-exchange", choices=choices, default="off", help=description)
