# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""SIESTA backend (``--qm_code siesta``): DFT-in-DFT, and WF-in-DFT with QComp ERIs.

**Licence boundary.**  SIESTA is GPL-3.0; this package is Apache-2.0.  No SIESTA code
is imported, linked or vendored here: only its plain-text ``.ORB_INDX`` is read, by the
parser below, and every matrix comes through EmbASI.  EmbASI's SIESTA adapter, however,
drives SIESTA through its ASI library (``$ASI_LIB_PATH``) *loaded into this Python
process*; only the basis probe runs the ``siesta`` executable.

**What SIESTA can supply** (checked against its source and real runs):

* overlap, the full Kohn-Sham ``H`` and the density matrix, in its numerical
  atomic-orbital (NAO) basis -- so ``hcore = H[0]`` and ``veff = H[dm] - H[0]`` follow
  from Hamiltonian evaluations, as for any :mod:`~.callback` backend;
* the AO-to-atom map and per-AO ``(n, l, m, zeta, polarisation)`` labels;
* **no exact exchange** in any release (the hybrid-functional branch, MR !518, is not
  merged), so there is no HF evaluator;
* **four-index AO ERIs** only from a library built with ``SIESTA_WITH_QCOMP`` and the ASI
  ERI export (:func:`siesta_library_has_eris`).  SIESTA computes them over Gaussian fits
  of its NAOs, which it also uses for S and H (``NAO2GTO.UseFittedNAOs``), so they share
  the matrices' basis and orbital order.  EmbASI returns them as an ``embasi.eri.AOERIs``,
  which serves ``eri_mo``/``eri_mo_mixed`` and, through ``get_jk``, exact exchange.

Without ERIs the backend declares ``hcore`` and ``energy_elec`` only: enough for
DFT-in-DFT, and the WF-in-DFT path (``xc_hl=HF``) refuses up front.  With them it also
declares ``eri`` and ``exact_exchange``.

**Caveat on WF-in-DFT one-electron terms.**  ``hcore = H[0]`` and ``veff_ll = H[dm] -
H[0]`` are SIESTA evaluations at *charged* densities, whose periodic Hartree potential
carries a box-dependent offset, while the ERIs are open-boundary.  The two-body ``h2``
the solver sees is right; the downfolded ``h1``/``e_core`` and the projection energy are
not yet trustworthy in absolute terms.  Spin-polarised (open-shell) SIESTA runs are not
supported through ASI.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from embasi_qiskit_integration.backends.callback import CallbackIntegrals, LayerEvaluator
from embasi_qiskit_integration.backends.registry import QMBackend, register_backend

#: Environment variable naming the directory with the ``<Element>.psml``/``.psf`` files.
PSEUDO_ENV = "SIESTA_PP_PATH"
#: Environment variable with the command that runs SIESTA (ASE's own convention).
COMMAND_ENV = "ASE_SIESTA_COMMAND"
#: Environment variable naming the ASI library EmbASI drives SIESTA through.
ASI_LIB_ENV = "ASI_LIB_PATH"
#: Symbols of a SIESTA ASI library that can export ERIs: the ASI ERI callback, and the
#: QComp module (``SIESTA_WITH_QCOMP``) that computes them.
_ERI_SYMBOLS = ("ASI_register_eri_callback", "__qcomp_eris_MOD_qcomp_setup_hfx")

_L_LETTER = "spdfghi"


@dataclass(frozen=True)
class SiestaOrbital:
    """One row of a SIESTA ``.ORB_INDX`` file (unit-cell orbitals only)."""

    index: int  # 0-based orbital index
    atom: int  # 0-based atom index
    species: str
    n: int
    l: int  # noqa: E741 - the angular-momentum quantum number
    m: int
    zeta: int
    polarisation: bool
    symbol: str  # SIESTA's own m label ("py", "Pdxy", ...)

    @property
    def shell(self) -> str:
        """``"2p"``, or ``"3d*"`` for a polarisation function (never a valence shell)."""
        return f"{self.n}{_L_LETTER[self.l]}{'*' if self.polarisation else ''}"


def read_orb_indx(path: str | Path) -> list[SiestaOrbital]:
    """Parse a SIESTA ``.ORB_INDX`` file (written with ``WriteOrbIndx true``).

    Only the unit-cell orbitals are returned (``isc == 0 0 0``), which is the AO basis of
    a Gamma-point molecular calculation.
    """
    out: list[SiestaOrbital] = []
    with open(path) as handle:
        for line in handle:
            parts = line.split()
            # io ia is spec iao n l m z p sym rc isc(3) iuo
            if len(parts) < 15 or not parts[0].isdigit():
                continue
            isc = tuple(int(x) for x in parts[12:15])
            if isc != (0, 0, 0):
                continue
            out.append(
                SiestaOrbital(
                    index=int(parts[0]) - 1,
                    atom=int(parts[1]) - 1,
                    species=parts[3],
                    n=int(parts[5]),
                    l=int(parts[6]),
                    m=int(parts[7]),
                    zeta=int(parts[8]),
                    polarisation=parts[9].upper().startswith("T"),
                    symbol=parts[10],
                )
            )
    if not out:
        raise ValueError(f"{path} holds no unit-cell orbitals; is it a SIESTA .ORB_INDX?")
    out.sort(key=lambda o: o.index)
    if [o.index for o in out] != list(range(len(out))):
        raise ValueError(f"{path}: orbital indices are not contiguous")
    return out


def _element(species: str) -> str:
    """The element of a SIESTA species label: ASE names them ``O.1``, ``Fe.2``, ..."""
    return species.split(".", 1)[0]


def ao_labels_from_orbitals(
    orbitals: Sequence[SiestaOrbital],
) -> list[tuple[int, str, str, str]]:
    """``(atom, element, shell, m)`` per AO, in the protocol's label convention.

    The element drops ASE's ``.N`` species suffix, so ``"O 2p"`` matches; polarisation
    functions carry a ``*`` (``"3d*"``) and never match a valence label.
    """
    return [(o.atom, _element(o.species), o.shell, o.symbol) for o in orbitals]


def basis_atoms_from_orbitals(orbitals: Sequence[SiestaOrbital]) -> np.ndarray:
    return np.array([o.atom for o in orbitals], dtype=int)


def probe_basis(atoms: Any, cfg: Any, *, directory: str | Path) -> list[SiestaOrbital]:
    """The NAO basis SIESTA builds for ``atoms``, from a zero-SCF-step run.

    A SIESTA basis is fixed by the species, the basis-size setting and the
    pseudopotentials, so one run with ``MaxSCFIterations 0`` (about a second) writes the
    ``.ORB_INDX`` the AO-to-atom map and labels are read from -- before any embedding
    evaluation, so the backend can be sized up front.
    """
    calc = siesta_calculator(cfg, xc=cfg.xc_ll, spin_polarised=False, directory=str(directory))
    calc.parameters["fdf_arguments"] = {
        **calc.parameters.get("fdf_arguments", {}),
        "MaxSCFIterations": 0,
        # ASE's own key spelling: it writes `SCFMustConverge True` itself, so a dotted
        # variant would leave two conflicting keys in the fdf.
        "SCFMustConverge": False,
    }
    probe = atoms.copy()
    probe.calc = calc
    try:
        probe.get_potential_energy()
    except Exception:  # noqa: BLE001 - an unconverged 0-step run may still have written it
        pass
    hits = sorted(Path(directory).glob("*.ORB_INDX"))
    if not hits:
        raise RuntimeError(f"SIESTA basis probe in {directory} wrote no .ORB_INDX")
    return read_orb_indx(hits[0])


# --------------------------------------------------------------------------- #
# Calculator construction and the registered backend
# --------------------------------------------------------------------------- #
def _embasi_supports(calc: Any) -> bool:
    """Whether EmbASI has a ``QMCodeAdapter`` for ``calc`` (a calculator or its class name)."""
    try:
        from embasi.qmcode_adapters import implemented_calculators
    except (ImportError, RuntimeError, OSError):  # EmbASI / its MPI not available
        return False
    name = calc if isinstance(calc, str) else type(calc).__name__
    return name in implemented_calculators


#: Vacuum (Angstrom) between periodic images of a molecule given without a cell.
MOLECULE_VACUUM = 10.0


def ensure_vacuum_cell(atoms: Any, vacuum: float = MOLECULE_VACUUM) -> None:
    """Give a cell-less molecule an orthorhombic box with ``vacuum`` between its images.

    SIESTA is always periodic.  Without ``LatticeVectors`` (ASE writes none for a zero
    cell) it picks an automatic cell that only keeps the orbitals of neighbouring images
    from overlapping -- about 6.4 x 8.0 x 6.5 Angstrom for water, not vacuum -- so the
    images interact through Hartree and xc.  Set in place, positions untouched, because
    EmbASI copies these very atoms into every layer; an explicit cell is left alone.
    """
    if np.any(np.asarray(atoms.cell)):
        return
    extent = np.ptp(np.asarray(atoms.get_positions(), dtype=float), axis=0)
    atoms.set_cell(np.diag(extent + float(vacuum)))


def siesta_calculator(
    cfg: Any, *, xc: str, spin_polarised: bool, directory: str, total_spin: int = 0
) -> Any:
    """ASE's file-based ``Siesta`` calculator for one embedding level.

    A spin-polarised run pins ``Spin.Total = total_spin`` (``n_alpha - n_beta``, the
    workflow's ``--spin``) with ``Spin.Fix``.  Without it SIESTA starts from a
    non-magnetic guess and an open shell converges to the *unpolarised* solution
    (checked: OH doublet gives N_alpha = N_beta = 3.5 and H_alpha == H_beta).

    Basis, mesh cutoff and pseudopotential path come from the workflow settings
    (``siesta_basis``, ``siesta_mesh_cutoff``, ``SIESTA_PP_PATH``); ``WriteOrbIndx`` is
    always on for :func:`probe_basis`.
    """
    from ase.calculators.siesta import Siesta

    pseudo = os.environ.get(PSEUDO_ENV)
    if not pseudo:
        raise RuntimeError(
            f"--qm_code siesta needs ${PSEUDO_ENV}: the directory holding the "
            "<Element>.psml (or .psf) pseudopotentials"
        )
    command = os.environ.get(COMMAND_ENV) or (
        f"{shutil.which('siesta')} < PREFIX.fdf > PREFIX.out" if shutil.which("siesta") else None
    )
    if command is None:
        raise RuntimeError(
            f"--qm_code siesta needs the siesta executable on PATH, or ${COMMAND_ENV}"
        )
    functional = {"PBE": ("GGA", "PBE"), "LDA": ("LDA", "PZ"), "PZ": ("LDA", "PZ")}.get(xc.upper())
    if functional is None:
        raise ValueError(
            f"--qm_code siesta: xc {xc!r} is not available (no exact exchange in a SIESTA "
            "release; use a semilocal functional such as PBE)"
        )
    return Siesta(
        command=command,
        directory=directory,
        xc=functional,
        basis_set=getattr(cfg, "siesta_basis", "DZP"),
        mesh_cutoff=float(getattr(cfg, "siesta_mesh_cutoff", 200.0)) * 13.605693122994,  # Ry->eV
        spin="collinear" if spin_polarised else "non-polarized",
        pseudo_path=pseudo,
        fdf_arguments={
            "WriteOrbIndx": True,
            **({"Spin.Fix": True, "Spin.Total": float(total_spin)} if spin_polarised else {}),
            # --scf_max_cycle is honoured by every backend.
            **(
                {"MaxSCFIterations": int(cfg.scf_max_cycle)}
                if getattr(cfg, "scf_max_cycle", None) is not None
                else {}
            ),
        },
    )


# --------------------------------------------------------------------------- #
# Two-electron integrals (QComp builds only)
# --------------------------------------------------------------------------- #
def siesta_library_has_eris(path: str | None = None) -> bool:
    """Whether the SIESTA ASI library at ``path`` (default ``$ASI_LIB_PATH``) exports ERIs.

    Never raises: a missing, unloadable or non-QComp library is simply ``False``.
    """
    path = path or os.environ.get(ASI_LIB_ENV)
    if not path or not os.path.exists(path):
        return False
    from ctypes import CDLL

    try:
        lib = CDLL(path)
    except OSError:
        return False
    return all(hasattr(lib, symbol) for symbol in _ERI_SYMBOLS)


def compute_eris(atoms: Any, calc: Any, *, directory: str | Path, nao: int) -> Any:
    """The AO ERIs of ``atoms`` in SIESTA's basis, from one EmbASI layer run.

    ERIs do not depend on the density and SIESTA computes them at the first SCF step,
    so a single-step run of ``calc`` (a copy; the original is left untouched) is enough.
    The layer is built on the same atoms, in the same (region-1-first) order, as every
    embedding layer, so the ERIs share their AO basis and order.  Returns an
    ``embasi.eri.AOERIs``.
    """
    from copy import deepcopy

    from embasi.atoms_embedding_asi import AtomsEmbed

    calc = deepcopy(calc)
    calc.parameters["fdf_arguments"] = {
        **calc.parameters.get("fdf_arguments", {}),
        "MaxSCFIterations": 1,
        # ASE's own key spelling (see probe_basis).
        "SCFMustConverge": False,
    }
    layer = AtomsEmbed(atoms, calc, embed_mask=None, outdir=str(directory))
    layer.export_eri = True
    layer.run_scf()
    eris = layer.eri
    if eris.nao != nao:
        raise RuntimeError(
            f"SIESTA exported ERIs for {eris.nao} basis functions, but the basis probe "
            f"found {nao}: the ERI run and the embedding do not share a basis"
        )
    return eris


class SiestaIntegrals(CallbackIntegrals):
    """:class:`CallbackIntegrals` over SIESTA, with an HF high level served by the ERIs.

    SIESTA has no HF calculator, so for ``xc_hl=HF`` the high-level mean field
    (:meth:`veff_hl`) is the ERIs' ``J - K/2``, the potential an HF ``calc_base_hl``
    would fold in.  Otherwise it is the high-level calculator's ``H[dm] - H[0]``.
    """

    def __init__(self, *args: Any, hl_is_hf: bool = False, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._hl_is_hf = bool(hl_is_hf)

    def veff_hl(self, dm: Any) -> np.ndarray:
        if not self._hl_is_hf:
            return super().veff_hl(dm)
        total = np.asarray(dm[0]) + np.asarray(dm[1]) if isinstance(dm, tuple) else dm
        return self.veff_hf(np.asarray(total))


@register_backend(
    "siesta",
    backend_only_settings={"siesta_basis": "DZP", "siesta_mesh_cutoff": 200.0},
)
def build_siesta_backend(atoms: Any, charge: int, cfg: Any) -> QMBackend:
    """SIESTA calculators plus a :class:`SiestaIntegrals` over them.

    With an ERI-capable library (:func:`siesta_library_has_eris`) the integrals carry the
    ERIs and exact exchange, and ``xc_hl=HF`` (WF-in-DFT) builds; otherwise only
    DFT-in-DFT does.
    """
    hl_is_hf = str(cfg.xc_hl).strip().upper() == "HF"
    with_eris = siesta_library_has_eris()
    if hl_is_hf and not with_eris:
        raise NotImplementedError(
            "--qm_code siesta supports DFT-in-DFT only without two-electron integrals: "
            "SIESTA has no exact exchange, so the WF-in-DFT downfold (xc_hl=HF) needs "
            f"the ERIs of a SIESTA ASI library built with SIESTA_WITH_QCOMP in "
            f"${ASI_LIB_ENV}.  Otherwise use a KS --xc_hl, or --qm_code pyscf."
        )
    if hl_is_hf and getattr(cfg, "relax_hf", False):
        raise NotImplementedError(
            "--relax_hf needs an HF calculation of subsystem A (A_HL) inside the QM code, "
            "and SIESTA has no Hartree-Fock; drop --relax_hf with --qm_code siesta"
        )
    spin_polarised = bool(cfg.spin != 0 or cfg.unrestricted)
    if hl_is_hf and spin_polarised:
        raise NotImplementedError(
            "--qm_code siesta: the WF-in-DFT path is restricted only (EmbASI's SIESTA "
            "adapter exports spin-unpolarised matrices)"
        )
    if charge != 0:
        raise NotImplementedError("--qm_code siesta: charged systems are not wired yet")
    # `--basis` names a Gaussian basis; SIESTA's NAO basis is `--siesta_basis`.  Refuse a
    # non-default one rather than silently run DZP in its place.
    if str(getattr(cfg, "basis", "sto-3g")).lower() != "sto-3g":
        raise ValueError(
            f"--basis {cfg.basis!r} is a Gaussian basis and has no effect with --qm_code "
            "siesta; set SIESTA's numerical-orbital basis with --siesta_basis (SZ/DZ/DZP...)"
        )
    # Before the calculators: building them needs $SIESTA_PP_PATH and the executable,
    # and a user without SIESTA should hear the real reason first.
    if not _embasi_supports("Siesta"):
        raise NotImplementedError(
            "--qm_code siesta: EmbASI has no QMCodeAdapter for ASE's Siesta calculator, "
            "so ProjectionEmbedding cannot drive SIESTA yet (EmbASI's registry lists "
            "only its supported codes).  This backend is ready on our side and works "
            "unchanged once EmbASI registers an adapter for 'Siesta'."
        )
    ensure_vacuum_cell(atoms)
    workdir = Path(getattr(cfg, "siesta_workdir", None) or "siesta_calc")
    # An HF high level has no SIESTA calculator of its own.  ProjectionEmbedding still
    # takes a calc_base_hl, which the WF path never runs (A_HL runs only for --relax_hf,
    # refused above), so it gets the low-level functional.
    calc_ll, calc_hl = (
        siesta_calculator(
            cfg,
            xc=xc,
            spin_polarised=spin_polarised,
            directory=str(workdir / level),
            total_spin=int(cfg.spin),
        )
        for xc, level in ((cfg.xc_ll, "ll"), (cfg.xc_ll if hl_is_hf else cfg.xc_hl, "hl"))
    )
    n_spin = 2 if spin_polarised else 1
    ev_ll = LayerEvaluator(atoms, calc_ll, n_spin=n_spin, label=str(workdir / "eval_ll"))
    # With an HF high level, veff_hl comes from the ERIs (SiestaIntegrals), so the
    # high-level evaluator is never called.
    ev_hl = (
        ev_ll
        if hl_is_hf
        else LayerEvaluator(atoms, calc_hl, n_spin=n_spin, label=str(workdir / "eval_hl"))
    )
    orbitals = probe_basis(atoms, cfg, directory=workdir / "basis_probe")
    eris = (
        compute_eris(atoms, calc_ll, directory=workdir / "eri", nao=len(orbitals))
        if with_eris
        else None
    )
    symbols = atoms.get_chemical_symbols()
    ints = SiestaIntegrals(
        ev_ll,
        ev_hl,
        None,  # no HF evaluator in SIESTA; exact exchange, if any, comes from the ERIs
        hl_is_hf=hl_is_hf,
        nao=len(orbitals),
        basis_atoms=basis_atoms_from_orbitals(orbitals),
        ao_labels=ao_labels_from_orbitals(orbitals),
        describe={
            "basis": f"siesta:{getattr(cfg, 'siesta_basis', 'DZP')}",
            "natm": len(atoms),
            "charge": int(charge),
            "spin": int(cfg.spin),
            "atom_coords": np.asarray(atoms.get_positions(), dtype=float),
            "atom_symbols": symbols,
            "xc_hl": str(cfg.xc_hl),
        },
        ll_spin_resolved=spin_polarised,
        eri_provider=eris,  # an embasi.eri.AOERIs (eri_mo, eri_mo_mixed, get_jk), or None
        cheap_evaluations=False,  # every evaluation is a full siesta run
    )
    return QMBackend(name="siesta", calc_ll=calc_ll, calc_hl=calc_hl, integrals=ints)
