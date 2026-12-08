"""In-process metadata-preserving PDB and PDBx/mmCIF parsers and writers."""

from __future__ import annotations

import contextlib
import dataclasses
import gzip
import io
import itertools
import logging
import math
import re
import string
import zlib
from collections.abc import Callable, Iterable, Iterator, Sequence
from collections.abc import Set as AbstractSet
from logging import Logger
from pathlib import Path
from typing import Any, Final, TextIO, TypeVar

import numpy as np
from numpy.typing import NDArray

from cgback.exceptions import InputFileError, InputFormatError, OutputFormatError
from cgback.system import HetatmRecord, System
from cgback.topology import (
    ALTERNATIVE_HEAVY_ATOM_NAME,
    ALTERNATIVE_HYDROGEN_ATOM_NAME,
    ALTERNATIVE_RESIDUE_NAME,
    BACKBONE_ATOM_TYPE_DECODER,
    BACKBONE_ATOM_TYPE_ENCODER,
    HEAVY_ATOM_ELEMENTS,
    HEAVY_ATOM_TYPE_DECODER,
    HEAVY_ATOM_TYPE_ENCODER,
    HYDROGEN_ATOM_ELEMENTS,
    HYDROGEN_ATOM_TYPE_DECODER,
    HYDROGEN_ATOM_TYPE_ENCODER,
    LOC_TYPE_DECODER,
    LOC_TYPE_ENCODER,
    NUM_HEAVY_SLOTS,
    NUM_HYDROGEN_SLOTS,
    PROTONATION_ALIAS_MAP,
    PROTONATION_OUTPUT_NAMES,
    RESIDUE_TYPE_123,
    RESIDUE_TYPE_321,
    RESIDUE_TYPE_DECODER,
    RESIDUE_TYPE_ENCODER,
    TerminalCaps,
    box_vectors_to_cell_params,
    cell_params_to_box_vectors,
    detect_disulfide_bonds_from_arrays,
    detect_terminal_caps,
    format_cryst1_from_cell,
    is_hydrogen_hetatm_name,
    normalize_hydrogen_atom_name,
    parse_cryst1_box,
    parse_cryst1_params,
)

__all__ = [
    "ALTERNATIVE_HEAVY_ATOM_NAME", "ALTERNATIVE_HYDROGEN_ATOM_NAME", "ALTERNATIVE_RESIDUE_NAME",
    "BACKBONE_ATOM_TYPE_DECODER", "BACKBONE_ATOM_TYPE_ENCODER", "HEAVY_ATOM_ELEMENTS",
    "HEAVY_ATOM_TYPE_DECODER", "HEAVY_ATOM_TYPE_ENCODER", "HYDROGEN_ATOM_ELEMENTS",
    "HYDROGEN_ATOM_TYPE_DECODER", "HYDROGEN_ATOM_TYPE_ENCODER", "LOC_TYPE_DECODER",
    "LOC_TYPE_ENCODER", "NUM_HEAVY_SLOTS", "NUM_HYDROGEN_SLOTS", "RESIDUE_TYPE_123",
    "RESIDUE_TYPE_321", "RESIDUE_TYPE_DECODER", "RESIDUE_TYPE_ENCODER",
    "chain_id_generator", "determine_heavy_mask", "determine_hydrogen_mask",
    "determine_loc_types", "load_systems_from_path", "make_intermediate_path",
    "system_from_cif_path", "system_from_pdb_path", "system_to_cif_string",
    "system_to_pdb_string", "systems_from_cif_path", "systems_from_pdb_path",
    "write_cif_from_system", "write_cif_models", "write_pdb_from_system",
    "write_pdb_models", "write_systems_to_path",
]

_LOGGER = logging.getLogger(__name__)
_DEFAULT_CA_CHAIN_BREAK_THRESHOLD = 4.5
_CA_SLOT = BACKBONE_ATOM_TYPE_ENCODER["CA"]
_NON_HYDROGEN_H_ELEMENTS = frozenset({"HG", "HE", "HF", "HO", "HS"})
_BASE36_UPPER = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_BASE36_LOWER = "0123456789abcdefghijklmnopqrstuvwxyz"
_CIF_ESD_RE = re.compile(r"\(\d+\)$")
_ScalarT = TypeVar("_ScalarT", bound=np.generic)
_CELL_TAGS = frozenset({
    "_cell.length_a", "_cell.length_b", "_cell.length_c",
    "_cell.angle_alpha", "_cell.angle_beta", "_cell.angle_gamma",
    "_cell.z_pdb", "_symmetry.space_group_name_h-m",
})


def _build_core_heavy_slot_mask() -> NDArray[np.bool_]:
    mask = np.zeros((len(RESIDUE_TYPE_DECODER), NUM_HEAVY_SLOTS), dtype=bool)
    for r_idx, names in enumerate(HEAVY_ATOM_TYPE_DECODER):
        n_atoms = len(names)
        mask[r_idx, :4] = True
        if n_atoms > 5:
            mask[r_idx, 5:n_atoms] = True
    return mask


_CORE_HEAVY_SLOT_MASK: Final[NDArray[np.bool_]] = _build_core_heavy_slot_mask()


def _is_gzip_path(path: Path) -> bool:
    return path.suffix.lower() == ".gz"


def _structure_format_from_path(path: Path) -> str | None:
    suffixes = [s.lower() for s in path.suffixes]
    if not suffixes:
        return None
    ext = suffixes[-2] if (len(suffixes) >= 2 and suffixes[-1] == ".gz") else suffixes[-1]
    return ext[1:] if ext in (".pdb", ".cif") else None


def _open_read(path: Path) -> TextIO:
    if _is_gzip_path(path):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def _open_write(path: Path) -> TextIO:
    if _is_gzip_path(path):
        return gzip.open(path, "wt", encoding="utf-8", newline="\n")
    return open(path, "w", encoding="utf-8", newline="\n")


@contextlib.contextmanager
def _open_input_text(path: Path) -> Iterator[TextIO]:
    try:
        with _open_read(path) as f:
            yield f
    except FileNotFoundError:
        raise
    except (OSError, EOFError, zlib.error, UnicodeDecodeError) as exc:
        raise InputFileError(f"Failed to read '{path}': {exc}") from exc


def make_intermediate_path(output_path: str | Path, suffix: str) -> Path:
    path = Path(output_path)
    if not suffix:
        return path
    if _is_gzip_path(path) and len(path.suffixes) >= 2:
        inner_ext = path.suffixes[-2]
        base_stem = path.name[: -(len(inner_ext) + len(path.suffix))]
        return path.with_name(f"{base_stem}_{suffix}{inner_ext}{path.suffix}")
    return path.with_name(f"{path.stem}_{suffix}{path.suffix}")


def _decode_hybrid36(s: str, width: int, raw: str) -> int:
    first = s[0]
    if "A" <= first <= "Z":
        alphabet, lower_add = _BASE36_UPPER, 0
    elif "a" <= first <= "z":
        alphabet, lower_add = _BASE36_LOWER, 26
    else:
        raise ValueError(f"Invalid integer field: {raw!r}")
    val = 0
    for ch in s:
        idx = alphabet.find(ch)
        if idx < 0:
            raise ValueError(f"Invalid integer field: {raw!r}")
        val = val * 36 + idx
    power = 36 ** (width - 1)
    return val + (lower_add - 10) * power + (10**width)


def _encode_hybrid36(value: int, width: int) -> str | None:
    power = 36 ** (width - 1)
    upper_span = 26 * power
    offset = value - (10**width)
    if offset < upper_span:
        val = offset + 10 * power
        alphabet = _BASE36_UPPER
    elif offset < 2 * upper_span:
        val = (offset - upper_span) + 10 * power
        alphabet = _BASE36_LOWER
    else:
        return None
    chars = []
    for _ in range(width):
        val, rem = divmod(val, 36)
        chars.append(alphabet[rem])
    return "".join(reversed(chars))


def _parse_pdb_int(raw: str, default: int = 0) -> int:
    """Parse decimal or Hybrid-36 PDB serial / residue number strings."""
    s = raw.strip()
    if not s:
        return default
    try:
        return int(s)
    except ValueError:
        pass
    width = len(s)
    if width in (4, 5):
        return _decode_hybrid36(s, width, raw)
    raise ValueError(f"Invalid integer field: {raw!r}")


def _parse_optional_float(
    raw: str, default: float, *, parse_fn: Callable[[str], float] = float
) -> float:
    if not raw:
        return default
    try:
        return parse_fn(raw)
    except ValueError:
        return default


def determine_loc_types(chain_ids: NDArray[np.uint32]) -> NDArray[np.uint8]:
    num_residues = len(chain_ids)
    if num_residues == 0:
        return np.empty(0, dtype=np.uint8)
    loc_types = np.full(num_residues, LOC_TYPE_ENCODER["MIDDLE"], dtype=np.uint8)
    loc_types[0] |= LOC_TYPE_ENCODER["NTER"]
    loc_types[-1] |= LOC_TYPE_ENCODER["CTER"]
    if num_residues > 1:
        breaks = chain_ids[1:] != chain_ids[:-1]
        loc_types[1:][breaks] |= LOC_TYPE_ENCODER["NTER"]
        loc_types[:-1][breaks] |= LOC_TYPE_ENCODER["CTER"]
    return loc_types


def determine_heavy_mask(
    residue_types: NDArray[np.uint8],
    loc_types: NDArray[np.uint8],
    heavy_coordinates: NDArray[np.float32],
) -> NDArray[np.bool_]:
    """Determine which residues are missing core heavy atoms (N, CA, C, O, or sidechain).

    Slot 4 (``OXT``) is intentionally excluded: C-terminal ``OXT`` is placed
    geometrically without overwriting existing experimental heavy atoms.
    """
    if len(residue_types) == 0:
        return np.empty(0, dtype=bool)
    required = _CORE_HEAVY_SLOT_MASK[residue_types]
    coords_finite = np.isfinite(heavy_coordinates).all(axis=-1)
    return np.asarray((required & ~coords_finite).any(axis=-1), dtype=bool)


def determine_hydrogen_mask(
    residue_types: NDArray[np.uint8],
    loc_types: NDArray[np.uint8],
    hydrogen_coordinates: NDArray[np.float32],
    *,
    heavy_coordinates: NDArray[np.float32] | None = None,
    disulfide_residues: AbstractSet[int] | None = None,
    protonation_states: NDArray[np.object_] | None = None,
    terminal_caps: TerminalCaps | None = None,
) -> NDArray[np.bool_]:
    """Determine which residues are missing required hydrogens.

    Accounts for N-terminal hydrogens, covalent ``ACE`` N-terminal caps,
    proline's missing amide H, histidine ``HID``/``HIE``/``HIP`` protonation
    states, carboxylic ``ASH``/``GLH`` protons, neutral ``LYN``, and
    ``CYX``/``CYM`` cysteines without ``HG``.
    """
    num_residues = len(residue_types)
    if num_residues == 0:
        return np.empty(0, dtype=bool)

    if disulfide_residues is None and heavy_coordinates is not None:
        disulfide_set: AbstractSet[int] = {
            idx
            for pair in detect_disulfide_bonds_from_arrays(
                residue_types,
                heavy_coordinates,
                protonation_states=protonation_states,
            )
            for idx in pair
        }
    else:
        disulfide_set = disulfide_residues if disulfide_residues is not None else frozenset()

    ace_c_idx = terminal_caps.ace_c_idx if terminal_caps is not None else {}

    hydrogen_mask = np.zeros(num_residues, dtype=bool)
    nter_flag = LOC_TYPE_ENCODER["NTER"]
    all_fin: NDArray[np.bool_] = np.asarray(np.isfinite(hydrogen_coordinates).all(axis=-1), dtype=bool)
    for residue in range(num_residues):
        res_type = int(residue_types[residue])
        num_atoms = len(HYDROGEN_ATOM_TYPE_DECODER[res_type])
        residue_name = RESIDUE_TYPE_DECODER[res_type]
        fin = all_fin[residue]
        nter_free = (int(loc_types[residue]) & nter_flag) == nter_flag and residue not in ace_c_idx
        nter_ok = bool(fin[0:3].all()) if nter_free else bool(fin[3])
        prot = (
            str(protonation_states[residue] or "").strip().upper()
            if protonation_states is not None
            else ""
        )

        if residue_name == "HIS":
            missing_core = not (nter_ok and fin[4:7].all() and fin[8:10].all())
            if prot == "HIP":
                missing_ring_nh = not (fin[7] and fin[10])
            elif prot == "HID":
                missing_ring_nh = not fin[7]
            elif prot == "HIE":
                missing_ring_nh = not fin[10]
            else:
                missing_ring_nh = not (fin[7] or fin[10])
            hydrogen_mask[residue] = missing_core or missing_ring_nh
        elif residue_name == "PRO":
            hydrogen_mask[residue] = not fin[0 if nter_free else 2 : num_atoms].all()
        elif residue_name == "LYS" and prot == "LYN":
            missing_base = not (nter_ok and fin[4:13].all())
            has_hz = bool(fin[13:15].all() or fin[14:16].all())
            hydrogen_mask[residue] = missing_base or not has_hz
        else:
            if residue_name == "CYS" and (residue in disulfide_set or prot in ("CYX", "CYM")):
                end = 7
            elif residue_name == "ASP":
                end = 8 if (prot == "ASH" or fin[7]) else 7
            elif residue_name == "GLU":
                end = 10 if (prot == "GLH" or fin[9]) else 9
            else:
                end = num_atoms
            hydrogen_mask[residue] = not (nter_ok and fin[4:end].all())

    return hydrogen_mask


def _altloc_rank(alt_loc: str) -> tuple[int, str]:
    if alt_loc in (" ", ".", "?"):
        return (0, "")
    if alt_loc == "A":
        return (1, "A")
    return (2, alt_loc)


def _is_hydrogen_atom(atom_name: str, element: str = "", *, is_polymer: bool = False) -> bool:
    elem = element.strip().upper()
    if elem and elem not in (".", "?"):
        return elem in ("H", "D")
    stripped = atom_name.strip().upper()
    if not stripped:
        return False
    if stripped[0].isdigit() and len(stripped) >= 2:
        stripped = stripped[1:]
    if not is_polymer and stripped in _NON_HYDROGEN_H_ELEMENTS:
        return False
    return stripped.startswith("H") or (
        stripped.startswith("D") and len(stripped) <= 4 and stripped not in {"DY", "DB", "DS"}
    )


def _is_hydrogen_hetatm(atom_name: str, element: str = "") -> bool:
    return is_hydrogen_hetatm_name(atom_name, element)


def _record_hetatm(
    hetatm_records: list[HetatmRecord],
    hetatm_by_key: dict[tuple[int, str, str, str, str, int, str, str], tuple[tuple[int, str], int]],
    rec: HetatmRecord,
    *,
    chain_group_id: int = 0,
    sub_group: str = "",
) -> int:
    rank = _altloc_rank(rec.alt_loc)
    key = (
        chain_group_id,
        sub_group,
        rec.record_type,
        rec.res_name,
        rec.chain_name,
        rec.res_num,
        rec.ins_code,
        rec.atom_name,
    )
    existing = hetatm_by_key.get(key)
    if existing is not None:
        prev_rank, existing_idx = existing
        if rec.alt_loc not in (" ", ".", "?") or prev_rank != (0, ""):
            if rank < prev_rank:
                prev = hetatm_records[existing_idx]
                rec.ter_before = prev.ter_before or rec.ter_before
                rec.ter_after = prev.ter_after or rec.ter_after
                if prev.before_residue_idx is not None:
                    rec.before_residue_idx = prev.before_residue_idx
                hetatm_records[existing_idx] = rec
                hetatm_by_key[key] = (rank, existing_idx)
            return existing_idx
    idx = len(hetatm_records)
    hetatm_records.append(rec)
    hetatm_by_key[key] = (rank, idx)
    return idx


def _log_passthrough_resnames(resnames: set[str], log: Logger) -> None:
    if resnames:
        log.info(
            f"Preserving non-protein ATOM residue(s) as rigid obstacles: {', '.join(sorted(resnames))}"
        )


class _ModelBuilder:
    """Accumulator for one parsed structure model using geometric slab growth."""

    __slots__ = (
        "_curr_h_alt", "_curr_heavy_alt", "_curr_res_alt", "_curr_res_name",
        "_curr_res_type", "_is_cif", "_log", "_passthrough_resnames",
        "cap", "chain_counter", "chain_names", "current_chain_key",
        "current_res_key", "force_new_chain", "heavy_b_factors",
        "heavy_coords", "heavy_occupancies", "het_chain_group",
        "hetatm_by_key", "hetatm_records", "hydrogen_b_factors",
        "hydrogen_coords", "ins_codes", "last_kind", "last_poly_split_key",
        "last_pt_chain", "last_pt_idx", "n", "orig_chain_ids",
        "pending_ter_for_passthrough", "protonations", "residue_numbers",
        "residue_types", "ter_after",
    )

    def __init__(
        self,
        *,
        is_cif: bool,
        passthrough_resnames: set[str] | None = None,
        log: Logger = _LOGGER,
    ) -> None:
        self._is_cif = is_cif
        self._passthrough_resnames = passthrough_resnames if passthrough_resnames is not None else set()
        self._log = log
        self.cap = 0
        self.n = 0
        self.heavy_coords: NDArray[np.float32] = np.empty((0, NUM_HEAVY_SLOTS, 3), dtype=np.float32)
        self.hydrogen_coords: NDArray[np.float32] = np.empty((0, NUM_HYDROGEN_SLOTS, 3), dtype=np.float32)
        self.heavy_b_factors: NDArray[np.float32] = np.empty((0, NUM_HEAVY_SLOTS), dtype=np.float32)
        self.hydrogen_b_factors: NDArray[np.float32] = np.empty((0, NUM_HYDROGEN_SLOTS), dtype=np.float32)
        self.heavy_occupancies: NDArray[np.float32] = np.empty((0, NUM_HEAVY_SLOTS), dtype=np.float32)
        self.orig_chain_ids: NDArray[np.uint32] = np.empty(0, dtype=np.uint32)
        self.residue_types: NDArray[np.uint8] = np.empty(0, dtype=np.uint8)
        self.residue_numbers: NDArray[np.int32] = np.empty(0, dtype=np.int32)
        self.ter_after: NDArray[np.bool_] = np.empty(0, dtype=bool)
        self.chain_names: list[str] = []
        self.ins_codes: list[str] = []
        self.protonations: list[str] = []
        self.hetatm_records: list[HetatmRecord] = []
        self.hetatm_by_key: dict[
            tuple[int, str, str, str, str, int, str, str], tuple[tuple[int, str], int]
        ] = {}
        self.force_new_chain = False
        self.current_chain_key: Any = None
        self.current_res_key: Any = None
        self.chain_counter = -1
        self.het_chain_group = 0
        self.last_kind: str | None = None
        self.pending_ter_for_passthrough = False
        self.last_pt_idx: int | None = None
        self.last_pt_chain: Any = None
        self.last_poly_split_key: Any = None
        self._curr_res_type = -1
        self._curr_res_name = ""
        self._curr_res_alt: tuple[int, str] = (0, "")
        self._curr_heavy_alt: dict[int, tuple[int, str]] = {}
        self._curr_h_alt: dict[int, tuple[int, str]] = {}

    def _grow(self) -> None:
        old_cap = self.cap
        new_cap = {0: 64, 64: 256, 256: 1024}.get(old_cap, old_cap * 2)
        n = self.n

        def _alloc(
            old: NDArray[_ScalarT], tail: tuple[int, ...], fill: float | bool | None, dtype: type[_ScalarT]
        ) -> NDArray[_ScalarT]:
            arr: NDArray[_ScalarT] = (
                np.empty((new_cap, *tail), dtype=dtype)
                if fill is None
                else np.full((new_cap, *tail), fill, dtype=dtype)
            )
            if n > 0:
                arr[:n] = old[:n]
            return arr

        self.heavy_coords = _alloc(self.heavy_coords, (NUM_HEAVY_SLOTS, 3), np.nan, np.float32)
        self.hydrogen_coords = _alloc(self.hydrogen_coords, (NUM_HYDROGEN_SLOTS, 3), np.nan, np.float32)
        self.heavy_b_factors = _alloc(self.heavy_b_factors, (NUM_HEAVY_SLOTS,), np.nan, np.float32)
        self.hydrogen_b_factors = _alloc(self.hydrogen_b_factors, (NUM_HYDROGEN_SLOTS,), np.nan, np.float32)
        self.heavy_occupancies = _alloc(self.heavy_occupancies, (NUM_HEAVY_SLOTS,), np.nan, np.float32)
        self.orig_chain_ids = _alloc(self.orig_chain_ids, (), None, np.uint32)
        self.residue_types = _alloc(self.residue_types, (), None, np.uint8)
        self.residue_numbers = _alloc(self.residue_numbers, (), None, np.int32)
        self.ter_after = _alloc(self.ter_after, (), False, np.bool_)
        self.cap = new_cap

    def handle_ter(self) -> None:
        if self.last_kind == "PASSTHROUGH_ATOM" and self.last_pt_idx is not None:
            self.hetatm_records[self.last_pt_idx].ter_after = True
        elif self.n > 0:
            self.ter_after[self.n - 1] = True
        self.force_new_chain = True
        self.current_res_key = None
        self.pending_ter_for_passthrough = True
        self.last_kind = None
        self.het_chain_group += 1

    def finalize(self) -> None:
        if (
            self._is_cif
            and self.last_kind == "PASSTHROUGH_ATOM"
            and self.last_pt_idx is not None
        ):
            self.hetatm_records[self.last_pt_idx].ter_after = True

    def _insert_atom(
        self, res_idx: int, atom_name: str, alt_loc: str,
        x: float, y: float, z: float, occupancy: float, b_factor: float, element: str,
    ) -> None:
        rank = _altloc_rank(alt_loc)
        res_name = self._curr_res_name
        is_h = _is_hydrogen_atom(atom_name, element, is_polymer=True) and (
            normalize_hydrogen_atom_name(res_name, atom_name) in HYDROGEN_ATOM_TYPE_ENCODER[res_name]
            or atom_name.lstrip("0123456789").upper().startswith("H")
        )
        if is_h:
            new_atom_name = normalize_hydrogen_atom_name(res_name, atom_name)
            encoder = HYDROGEN_ATOM_TYPE_ENCODER[res_name]
            alt_dict, coords_arr, bfac_arr = self._curr_h_alt, self.hydrogen_coords, self.hydrogen_b_factors
        else:
            new_atom_name = ALTERNATIVE_HEAVY_ATOM_NAME[res_name].get(atom_name, atom_name)
            encoder = HEAVY_ATOM_TYPE_ENCODER[res_name]
            alt_dict, coords_arr, bfac_arr = self._curr_heavy_alt, self.heavy_coords, self.heavy_b_factors

        if new_atom_name != atom_name:
            self._log.warning(f"Renaming {atom_name} to {new_atom_name} in {res_name}:{res_idx}")
            atom_name = new_atom_name
        atom_type = encoder.get(atom_name)
        if atom_type is None:
            self._log.warning(f"Unknown atom name: {atom_name} in {res_name}:{res_idx}")
            return
        prev_rank = alt_dict.get(atom_type)
        if prev_rank is None or rank < prev_rank:
            alt_dict[atom_type] = rank
            coords_arr[res_idx, atom_type] = (x, y, z)
            bfac_arr[res_idx, atom_type] = b_factor
            if not is_h:
                self.heavy_occupancies[res_idx, atom_type] = occupancy

    def add_record(
        self,
        *,
        is_atom: bool,
        is_poly_mse: bool,
        atom_name: str,
        alt_loc: str,
        raw_res_name: str,
        raw_chain: str,
        chain_split_key: Any,
        res_num_str: str,
        ins_code: str,
        x: float,
        y: float,
        z: float,
        occupancy: float,
        b_factor: float,
        element: str,
        charge: str,
        sub_group: str = "",
        err_loc: str = "",
    ) -> None:
        res_name = ALTERNATIVE_RESIDUE_NAME.get(raw_res_name, raw_res_name)
        res_type = RESIDUE_TYPE_ENCODER.get(res_name)
        is_cif = self._is_cif

        if (is_atom or is_poly_mse) and res_type is not None:
            try:
                res_num = int(res_num_str) if is_cif else _parse_pdb_int(res_num_str)
            except ValueError as exc:
                label = "sequence id" if is_cif else "residue number"
                raise InputFileError(f"Invalid {label} {res_num_str!r} {err_loc}.") from exc

            protonation = PROTONATION_ALIAS_MAP.get(raw_res_name, "")
            if (
                is_cif
                and self.last_kind == "PASSTHROUGH_ATOM"
                and self.last_pt_idx is not None
                and chain_split_key != self.last_pt_chain
            ):
                self.hetatm_records[self.last_pt_idx].ter_after = True
                self.het_chain_group += 1

            self.pending_ter_for_passthrough = False
            new_chain = (
                self.force_new_chain
                or self.current_chain_key is None
                or chain_split_key != self.current_chain_key
            )
            res_key = (chain_split_key, res_num, ins_code)
            new_residue = new_chain or (res_key != self.current_res_key)

            if new_chain:
                if is_cif:
                    if self.current_chain_key is not None and self.last_kind != "PASSTHROUGH_ATOM":
                        self.het_chain_group += 1
                elif self.current_chain_key is not None and not self.force_new_chain:
                    self.het_chain_group += 1
                if self.n > 0 and not self.ter_after[self.n - 1]:
                    self.ter_after[self.n - 1] = True
                self.chain_counter += 1
                self.current_chain_key = chain_split_key
                self.force_new_chain = False

            self.last_kind = "POLY"
            self.last_poly_split_key = chain_split_key
            alt_rank = _altloc_rank(alt_loc)
            if new_residue:
                self.current_res_key = res_key
                res_idx = self.n
                if res_name != raw_res_name:
                    self._log.warning(
                        f"Renaming {raw_res_name}:{res_idx} to {res_name}:{res_idx}"
                    )
                if res_idx >= self.cap:
                    self._grow()
                self.chain_names.append(raw_chain)
                self.ins_codes.append(ins_code)
                self.protonations.append(protonation)
                self.n += 1
            else:
                res_idx = self.n - 1
                if res_type != self._curr_res_type:
                    if alt_rank >= self._curr_res_alt:
                        return
                    for arr in (
                        self.heavy_coords, self.hydrogen_coords, self.heavy_b_factors,
                        self.hydrogen_b_factors, self.heavy_occupancies,
                    ):
                        arr[res_idx] = np.nan
                    self.ter_after[res_idx] = False
                    self.chain_names[res_idx] = raw_chain
                    self.ins_codes[res_idx] = ins_code
                    self.protonations[res_idx] = protonation
                elif alt_rank < self._curr_res_alt:
                    self._curr_res_alt = alt_rank

            if new_residue or res_type != self._curr_res_type:
                self.orig_chain_ids[res_idx] = self.chain_counter
                self.residue_types[res_idx] = res_type
                self.residue_numbers[res_idx] = res_num
                self._curr_res_type = res_type
                self._curr_res_name = res_name
                self._curr_res_alt = alt_rank
                self._curr_heavy_alt.clear()
                self._curr_h_alt.clear()

            self._insert_atom(self.n - 1, atom_name, alt_loc, x, y, z, occupancy, b_factor, element)
            return

        if is_atom:
            self._passthrough_resnames.add(raw_res_name)
            rec_before_idx: int | None = self.n
            rec_ter_before = False if is_cif else self.pending_ter_for_passthrough
            if (
                self.last_kind == "PASSTHROUGH_ATOM"
                and self.last_pt_idx is not None
                and chain_split_key != self.last_pt_chain
            ):
                self.hetatm_records[self.last_pt_idx].ter_after = True
                rec_ter_before = True
                self.het_chain_group += 1
            elif (
                self.last_kind == "POLY"
                and self.n > 0
                and chain_split_key != self.last_poly_split_key
            ):
                rec_ter_before = True
                if is_cif:
                    self.ter_after[self.n - 1] = True
                self.het_chain_group += 1
            self.pending_ter_for_passthrough = False
        else:
            rec_before_idx = None
            rec_ter_before = False

        try:
            res_num = (int(res_num_str) if res_num_str else 0) if is_cif else _parse_pdb_int(res_num_str, default=0)
        except ValueError:
            res_num = 0

        saved_idx = _record_hetatm(
            self.hetatm_records,
            self.hetatm_by_key,
            HetatmRecord(
                atom_name=atom_name, alt_loc=alt_loc, res_name=raw_res_name,
                chain_name=raw_chain, res_num=res_num, ins_code=ins_code,
                x=x, y=y, z=z, occupancy=occupancy, b_factor=b_factor,
                element=element, charge=charge,
                record_type="ATOM" if is_atom else "HETATM",
                before_residue_idx=rec_before_idx, ter_before=rec_ter_before, ter_after=False,
            ),
            chain_group_id=self.het_chain_group,
            sub_group=sub_group,
        )
        if is_atom:
            self.last_kind = "PASSTHROUGH_ATOM"
            self.last_pt_chain = chain_split_key
            self.last_pt_idx = saved_idx

    def assemble(
        self,
        cryst1: str | None,
        box_vectors: NDArray[np.float64] | None,
        *,
        chain_break_cutoff: float = _DEFAULT_CA_CHAIN_BREAK_THRESHOLD,
        log: Logger = _LOGGER,
    ) -> System:
        n = self.n
        if box_vectors is None and cryst1 is not None:
            box_vectors = parse_cryst1_box(cryst1)

        trim_copy = n > 0 and n < (self.cap // 2)

        def _trim(arr: NDArray[_ScalarT]) -> NDArray[_ScalarT]:
            sl = arr[:n]
            return sl.copy() if trim_copy else sl

        residue_types: NDArray[np.uint8] = _trim(self.residue_types)
        heavy_coordinates: NDArray[np.float32] = _trim(self.heavy_coords)
        hydrogen_coordinates: NDArray[np.float32] = _trim(self.hydrogen_coords)
        heavy_b_factors: NDArray[np.float32] = _trim(self.heavy_b_factors)
        hydrogen_b_factors: NDArray[np.float32] = _trim(self.hydrogen_b_factors)
        heavy_occupancies: NDArray[np.float32] = _trim(self.heavy_occupancies)
        residue_numbers: NDArray[np.int32] = _trim(self.residue_numbers)
        ter_after_residue: NDArray[np.bool_] = _trim(self.ter_after)
        chain_names = np.empty(n, dtype=object)
        insertion_codes = np.empty(n, dtype=object)
        protonation_states = np.empty(n, dtype=object)

        if n == 0:
            chain_ids = np.empty(0, dtype=np.uint32)
            loc_types = determine_loc_types(chain_ids)
            heavy_mask = determine_heavy_mask(residue_types, loc_types, heavy_coordinates)
            hydrogen_mask = determine_hydrogen_mask(residue_types, loc_types, hydrogen_coordinates)
            is_chain_break_after = np.empty(0, dtype=bool)
        else:
            orig_chain_ids = self.orig_chain_ids[:n]
            chain_ids = np.empty(n, dtype=np.uint32)
            chain_names[:] = self.chain_names
            insertion_codes[:] = self.ins_codes
            protonation_states[:] = self.protonations
            is_chain_break_after = np.zeros(n, dtype=bool)

            chain_ids[0] = orig_chain_ids[0]
            check_breaks = chain_break_cutoff > 0.0
            break_count = 0
            if n > 1:
                ca_all = heavy_coordinates[:, _CA_SLOT, :]
                dists = np.linalg.norm(ca_all[1:] - ca_all[:-1], axis=-1)
                finite_pair = np.isfinite(ca_all[1:]).all(axis=-1) & np.isfinite(ca_all[:-1]).all(
                    axis=-1
                )
                same_orig = orig_chain_ids[1:] == orig_chain_ids[:-1]
                ca_breaks = (
                    same_orig & finite_pair & (dists.astype(np.float64) > chain_break_cutoff)
                    if check_breaks
                    else np.zeros(n - 1, dtype=bool)
                )
                break_count = int(np.count_nonzero(ca_breaks))
                ter_after_residue[:-1] |= (~same_orig) | ca_breaks
                is_chain_break_after[:-1] = ca_breaks
                chain_ids[1:] = orig_chain_ids[1:] + np.cumsum(ca_breaks, dtype=np.uint32)
            ter_after_residue[-1] = True

            if break_count > 0:
                log.warning(
                    f"Detected {break_count} CA-CA chain break(s) > {chain_break_cutoff:.2f} Å; "
                    "split into separate chain segments (adjust with --chain-break-cutoff)."
                )

            loc_types = determine_loc_types(chain_ids)
            heavy_mask = determine_heavy_mask(residue_types, loc_types, heavy_coordinates)
            hydrogen_mask = np.zeros(n, dtype=bool)

        hetatm_records_out = self.hetatm_records if self.hetatm_records else None
        hetatm_coords_list = [
            [rec.x, rec.y, rec.z]
            for rec in self.hetatm_records
            if not _is_hydrogen_hetatm(rec.atom_name, rec.element)
            and math.isfinite(rec.x) and math.isfinite(rec.y) and math.isfinite(rec.z)
        ]
        hetatm_coords_out = np.asarray(hetatm_coords_list, dtype=np.float32) if hetatm_coords_list else None

        arrays_to_check: list[NDArray[Any]] = [heavy_coordinates, hydrogen_coordinates] if n > 0 else []
        if hetatm_coords_out is not None and len(hetatm_coords_out) > 0:
            arrays_to_check.append(hetatm_coords_out)
        max_abs = max(
            (float(np.max(np.abs(a[fin]))) for a in arrays_to_check if np.any(fin := np.isfinite(a))),
            default=0.0,
        )
        if max_abs >= 1e5:
            log.warning(
                f"Large coordinate magnitude ({max_abs:.1f} Å >= 1e5 Å) may experience float32 precision loss."
            )

        system = System(
            chain_ids=chain_ids, residue_types=residue_types, loc_types=loc_types,
            heavy_coordinates=heavy_coordinates, hydrogen_coordinates=hydrogen_coordinates,
            heavy_mask=heavy_mask, hydrogen_mask=hydrogen_mask,
            chain_names=chain_names, residue_numbers=residue_numbers,
            insertion_codes=insertion_codes, ter_after_residue=ter_after_residue,
            cryst1=cryst1, box_vectors=box_vectors,
            hetatm_records=hetatm_records_out, hetatm_coordinates=hetatm_coords_out,
            protonation_states=protonation_states,
            heavy_b_factors=heavy_b_factors, hydrogen_b_factors=hydrogen_b_factors,
            heavy_occupancies=heavy_occupancies, is_chain_break_after=is_chain_break_after,
        )
        if n > 0:
            caps = detect_terminal_caps(system)
            system.hydrogen_mask = determine_hydrogen_mask(
                residue_types, loc_types, hydrogen_coordinates,
                heavy_coordinates=heavy_coordinates,
                protonation_states=protonation_states,
                terminal_caps=caps,
            )
        return system


def systems_from_pdb_path(
    pdb_path: Path | str,
    logger: Logger | None = None,
    *,
    all_models: bool = True,
    chain_break_cutoff: float = _DEFAULT_CA_CHAIN_BREAK_THRESHOLD,
) -> list[System]:
    """Parse one or all MODEL blocks from a PDB (or .pdb.gz) file."""
    log = logger if logger is not None else _LOGGER
    path = Path(pdb_path)
    global_cryst1: str | None = None
    model_cryst1: str | None = None

    models_data: list[tuple[_ModelBuilder, str | None]] = []
    passthrough_atom_resnames: set[str] = set()
    builder = _ModelBuilder(
        is_cif=False, passthrough_resnames=passthrough_atom_resnames, log=log
    )

    seen_model = False
    in_model = True
    in_explicit_model = False
    total_models = 0

    def _flush_model(*, force: bool = False) -> None:
        nonlocal builder, model_cryst1
        eff_cryst1 = model_cryst1 if model_cryst1 is not None else global_cryst1
        if force or builder.n > 0 or builder.hetatm_records:
            models_data.append((builder, eff_cryst1))
            builder = _ModelBuilder(
                is_cif=False, passthrough_resnames=passthrough_atom_resnames, log=log
            )
        model_cryst1 = None

    with _open_input_text(path) as f:
        for line_num, line in enumerate(f, start=1):
            if line.startswith("MODEL"):
                total_models += 1
                if not seen_model:
                    seen_model = True
                    if builder.n > 0 or builder.hetatm_records:
                        # Pre-MODEL coordinates belong to a distinct initial model
                        total_models += 1
                        _flush_model(force=True)
                        in_model = in_explicit_model = all_models
                    else:
                        in_model = in_explicit_model = True
                elif all_models:
                    if in_explicit_model or builder.n > 0 or builder.hetatm_records:
                        _flush_model(force=in_explicit_model)
                    in_model = in_explicit_model = True
                else:
                    in_model = in_explicit_model = False
                continue
            if line.startswith("ENDMDL"):
                if seen_model and in_model:
                    if all_models:
                        _flush_model(force=in_explicit_model)
                    in_model = in_explicit_model = False
                elif not seen_model and (builder.n > 0 or builder.hetatm_records):
                    total_models += 1
                    _flush_model(force=True)
                    seen_model = True
                    in_model = in_explicit_model = False
                continue
            if line[:6].strip() == "END":
                break
            if seen_model and not in_model:
                continue

            if line.startswith("CRYST1"):
                cryst_line = line.rstrip("\r\n")
                if not seen_model and global_cryst1 is None:
                    global_cryst1 = cryst_line
                elif seen_model and model_cryst1 is None:
                    model_cryst1 = cryst_line
                continue
            if line.startswith("TER"):
                builder.handle_ter()
                continue

            is_atom, is_hetatm = line.startswith("ATOM  "), line.startswith("HETATM")
            if not (is_atom or is_hetatm):
                continue

            padded = line.rstrip("\r\n").ljust(80)
            atom_name, alt_loc = padded[12:16].strip(), padded[16]
            raw_res_name, raw_chain = padded[17:20].strip(), padded[21]
            res_num_str, ins_code = padded[22:26].strip(), padded[26]
            try:
                x, y, z = float(padded[30:38]), float(padded[38:46]), float(padded[46:54])
            except ValueError as exc:
                raise InputFileError(f"Malformed coordinates in '{path}' at line {line_num}.") from exc
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                raise InputFileError(f"Non-finite coordinates in '{path}' at line {line_num}.")

            occupancy = _parse_optional_float(padded[54:60].strip(), 1.0)
            b_factor = _parse_optional_float(padded[60:66].strip(), 0.0)
            if not (math.isfinite(occupancy) and math.isfinite(b_factor)):
                raise InputFileError(f"Non-finite occupancy or B-factor in '{path}' at line {line_num}.")

            is_poly_mse = (
                is_hetatm
                and raw_res_name == "MSE"
                and (
                    atom_name in ("N", "CA", "C", "O")
                    or (
                        not builder.force_new_chain
                        and builder.current_chain_key == raw_chain
                        and builder.last_kind == "POLY"
                    )
                )
            )
            builder.add_record(
                is_atom=is_atom, is_poly_mse=is_poly_mse, atom_name=atom_name, alt_loc=alt_loc,
                raw_res_name=raw_res_name, raw_chain=raw_chain, chain_split_key=raw_chain,
                res_num_str=res_num_str, ins_code=ins_code, x=x, y=y, z=z,
                occupancy=occupancy, b_factor=b_factor,
                element=padded[76:78].strip(), charge=padded[78:80].strip(),
                err_loc=f"in '{path}' at line {line_num}",
            )

    if builder.n > 0 or builder.hetatm_records or (all_models and in_explicit_model):
        _flush_model(force=all_models and in_explicit_model)

    _log_passthrough_resnames(passthrough_atom_resnames, log)

    if not all_models and total_models > 1:
        log.warning(
            f"Input PDB contains {total_models} models; only the first MODEL was parsed "
            "(use --all-models to process every model)."
        )

    if not models_data:
        return [
            _ModelBuilder(is_cif=False, log=log).assemble(
                global_cryst1, None, chain_break_cutoff=chain_break_cutoff, log=log
            )
        ]

    return [
        mb.assemble(frame_cryst1, None, chain_break_cutoff=chain_break_cutoff, log=log)
        for mb, frame_cryst1 in models_data
    ]


def system_from_pdb_path(
    pdb_path: Path | str,
    logger: Logger | None = None,
    *,
    chain_break_cutoff: float = _DEFAULT_CA_CHAIN_BREAK_THRESHOLD,
) -> System:
    return systems_from_pdb_path(
        pdb_path, logger=logger, all_models=False, chain_break_cutoff=chain_break_cutoff
    )[0]


def _can_cif_quote(value: str, quote: str) -> bool:
    if "\n" in value or "\r" in value:
        return False
    n = len(value)
    for i, ch in enumerate(value):
        if ch == quote and (i + 1 == n or value[i + 1].isspace()):
            return False
    return True


def _format_cif_field(value: str) -> str:
    if not value:
        return "."
    low = value.lower()
    needs_quote = (
        value in (".", "?")
        or value[0] in ("_", "#", "$", "[", "]", ";")
        or low in ("loop_", "stop_", "global_")
        or low.startswith(("data_", "save_"))
        or any(ch.isspace() or ch in ("'", '"') for ch in value)
    )
    if not needs_quote:
        return value
    if _can_cif_quote(value, '"'):
        return f'"{value}"'
    if _can_cif_quote(value, "'"):
        return f"'{value}'"
    if not any(line.startswith(";") for line in value.splitlines()):
        return f"\n;{value}\n;\n"
    return '"' + value.replace('"', "'") + '"'


def _parse_cif_float(raw: str) -> float:
    s = raw.strip()
    if not s:
        raise ValueError("empty float string")
    s = _CIF_ESD_RE.sub("", s)
    return float(s)


def _iter_cif_tokens(lines: Iterable[str]) -> Iterator[tuple[str, bool]]:
    """Yield (token, is_quoted) pairs from an mmCIF stream, handling ';' multiline text blocks."""
    in_semicolon = False
    semi_buf: list[str] = []
    for raw_line in lines:
        if in_semicolon:
            if raw_line.startswith(";"):
                yield ("\n".join(semi_buf), True)
                semi_buf = []
                in_semicolon = False
            else:
                semi_buf.append(raw_line.rstrip("\r\n"))
            continue
        if raw_line.startswith(";"):
            in_semicolon = True
            semi_buf = [raw_line[1:].rstrip("\r\n")]
            continue
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "'" not in stripped and '"' not in stripped and "#" not in stripped:
            for tok in stripped.split():
                yield (tok, False)
            continue
        i = 0
        n = len(stripped)
        while i < n:
            while i < n and stripped[i].isspace():
                i += 1
            if i >= n:
                break
            ch = stripped[i]
            if ch == "#":
                break
            if ch in ("'", '"'):
                quote = ch
                i += 1
                start = i
                while i < n:
                    if stripped[i] == quote and (i + 1 == n or stripped[i + 1].isspace()):
                        break
                    i += 1
                yield (stripped[start:i], True)
                if i < n and stripped[i] == quote:
                    i += 1
            else:
                start = i
                while i < n and not stripped[i].isspace():
                    i += 1
                yield (stripped[start:i], False)


def systems_from_cif_path(
    cif_path: Path | str,
    logger: Logger | None = None,
    *,
    all_models: bool = True,
    chain_break_cutoff: float = _DEFAULT_CA_CHAIN_BREAK_THRESHOLD,
) -> list[System]:
    """Parse one or all models from an mmCIF (or .cif.gz) file."""
    log = logger if logger is not None else _LOGGER
    path = Path(cif_path)

    block_cell_vals: dict[int, dict[str, str]] = {0: {}}
    block_space_group: dict[int, str] = {0: "P 1"}
    block_z_value: dict[int, int] = {0: 1}
    block_idx = 0
    seen_data_block = False

    model_order: list[tuple[int, str]] = []
    model_builders: dict[tuple[int, str], _ModelBuilder] = {}
    passthrough_atom_resnames: set[str] = set()

    first_model: tuple[int, str] | None = None
    extra_models_seen: set[tuple[int, str]] = set()

    def _process_atom_row(
        values: list[str],
        quoted_flags: list[bool],
        col_idx: dict[str, int],
        cur_block: int,
    ) -> None:
        nonlocal first_model

        def _get(col: str, default: str = "", *, strip: bool = True) -> str:
            c = col_idx.get(col)
            if c is None:
                return default
            val = values[c]
            if not quoted_flags[c] and val in (".", "?"):
                return default
            return val.strip() if strip else val

        group_pdb = _get("_atom_site.group_pdb", "ATOM").upper()
        if group_pdb not in ("ATOM", "HETATM"):
            return

        model_num = _get("_atom_site.pdbx_pdb_model_num", "1") or "1"
        model_key = (cur_block, model_num)
        if first_model is None:
            first_model = model_key
        elif not all_models and model_key != first_model:
            extra_models_seen.add(model_key)
            return

        builder = model_builders.get(model_key)
        if builder is None:
            model_order.append(model_key)
            builder = _ModelBuilder(
                is_cif=True, passthrough_resnames=passthrough_atom_resnames, log=log
            )
            model_builders[model_key] = builder

        atom_name = _get("_atom_site.auth_atom_id") or _get("_atom_site.label_atom_id")
        raw_res_name = _get("_atom_site.auth_comp_id") or _get("_atom_site.label_comp_id")
        raw_auth_chain = _get("_atom_site.auth_asym_id", strip=False)
        auth_chain = raw_auth_chain.strip() if raw_auth_chain.strip() else raw_auth_chain
        label_chain = _get("_atom_site.label_asym_id")
        raw_chain = auth_chain or label_chain or " "
        chain_split_key = (label_chain or raw_chain, raw_chain)
        seq_str = _get("_atom_site.auth_seq_id") or _get("_atom_site.label_seq_id")
        label_seq_raw = _get("_atom_site.label_seq_id", "")
        alt_raw = _get("_atom_site.label_alt_id", " ", strip=False)
        alt_loc = alt_raw[0] if alt_raw else " "
        ins_raw = _get("_atom_site.pdbx_pdb_ins_code", " ", strip=False)
        ins_code = ins_raw[0] if ins_raw else " "

        x_str, y_str, z_str = _get("_atom_site.cartn_x"), _get("_atom_site.cartn_y"), _get("_atom_site.cartn_z")
        if not x_str or not y_str or not z_str:
            raise InputFileError(f"Missing coordinates in '{path}'.")
        try:
            x, y, z = _parse_cif_float(x_str), _parse_cif_float(y_str), _parse_cif_float(z_str)
        except ValueError as exc:
            raise InputFileError(f"Malformed coordinates in '{path}'.") from exc
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise InputFileError(f"Non-finite coordinates in '{path}'.")

        occupancy = _parse_optional_float(_get("_atom_site.occupancy"), 1.0, parse_fn=_parse_cif_float)
        b_factor = _parse_optional_float(_get("_atom_site.b_iso_or_equiv"), 0.0, parse_fn=_parse_cif_float)
        if not (math.isfinite(occupancy) and math.isfinite(b_factor)):
            raise InputFileError(f"Non-finite occupancy or B-factor in '{path}'.")

        is_poly_mse = (
            group_pdb == "HETATM"
            and raw_res_name == "MSE"
            and (label_seq_raw != "" or "_atom_site.label_seq_id" not in col_idx)
        )
        builder.add_record(
            is_atom=(group_pdb == "ATOM"), is_poly_mse=is_poly_mse, atom_name=atom_name,
            alt_loc=alt_loc, raw_res_name=raw_res_name, raw_chain=raw_chain,
            chain_split_key=chain_split_key, res_num_str=seq_str, ins_code=ins_code,
            x=x, y=y, z=z, occupancy=occupancy, b_factor=b_factor,
            element=_get("_atom_site.type_symbol"), charge=_get("_atom_site.pdbx_formal_charge"),
            sub_group=label_chain, err_loc=f"in '{path}'",
        )

    def _apply_cell_tag(b_idx: int, tag_low: str, val_tok: str) -> None:
        if tag_low == "_symmetry.space_group_name_h-m":
            block_space_group[b_idx] = val_tok.strip() or "P 1"
        elif tag_low == "_cell.z_pdb":
            with contextlib.suppress(ValueError, OverflowError):
                zf = _parse_cif_float(val_tok)
                if math.isfinite(zf):
                    block_z_value[b_idx] = int(zf)
        else:
            block_cell_vals.setdefault(b_idx, {})[tag_low] = val_tok

    with _open_input_text(path) as f:
        tok_iter = _iter_cif_tokens(f)
        pending: tuple[str, bool] | None = None

        def _next_tok() -> tuple[str, bool] | None:
            nonlocal pending
            if pending is not None:
                t, pending = pending, None
                return t
            return next(tok_iter, None)

        while (item := _next_tok()) is not None:
            tok, quoted = item
            tok_low = tok.lower()
            if not quoted and tok_low.startswith("data_"):
                if seen_data_block:
                    block_idx += 1
                seen_data_block = True
                block_cell_vals.setdefault(block_idx, {})
                block_space_group.setdefault(block_idx, "P 1")
                block_z_value.setdefault(block_idx, 1)
            elif not quoted and tok_low == "loop_":
                headers: list[str] = []
                col_idx: dict[str, int] = {}
                while (nxt := _next_tok()) is not None:
                    ntok, nq = nxt
                    if not nq and ntok.startswith("_"):
                        ntok_low = ntok.lower()
                        col_idx[ntok_low] = len(headers)
                        headers.append(ntok_low)
                    else:
                        pending = nxt
                        break
                n_cols = len(headers)
                if n_cols == 0:
                    continue
                is_atom_loop = any(h.startswith("_atom_site.") for h in headers)
                is_cell_loop = (not is_atom_loop) and any(h in _CELL_TAGS for h in headers)
                row_buf: list[str] = []
                row_q_buf: list[bool] = []
                while (nxt := _next_tok()) is not None:
                    ntok, nq = nxt
                    ntok_low = ntok.lower()
                    if not nq and (
                        ntok_low in ("loop_", "stop_", "global_")
                        or ntok_low.startswith(("data_", "save_", "_"))
                    ):
                        pending = nxt
                        break
                    if is_atom_loop or is_cell_loop:
                        row_buf.append(ntok)
                        row_q_buf.append(nq)
                        if len(row_buf) == n_cols:
                            if is_atom_loop:
                                _process_atom_row(row_buf, row_q_buf, col_idx, block_idx)
                            else:
                                for col_tag, col_val, col_q in zip(headers, row_buf, row_q_buf, strict=True):
                                    if col_tag in _CELL_TAGS and (col_q or col_val not in (".", "?")):
                                        _apply_cell_tag(block_idx, col_tag, col_val)
                            row_buf, row_q_buf = [], []
                if is_atom_loop and row_buf:
                    raise InputFileError(
                        f"Truncated _atom_site loop row in '{path}' (expected {n_cols} columns, got {len(row_buf)})."
                    )
            elif not quoted and tok_low in _CELL_TAGS and (val_item := _next_tok()) is not None:
                val_tok, val_q = val_item
                if val_q or val_tok not in (".", "?"):
                    _apply_cell_tag(block_idx, tok_low, val_tok)

    block_cryst: dict[int, tuple[str | None, NDArray[np.float64] | None]] = {}
    for b_idx, cvals in block_cell_vals.items():
        c1: str | None = None
        bv: NDArray[np.float64] | None = None
        if {"_cell.length_a", "_cell.length_b", "_cell.length_c"} <= cvals.keys():
            with contextlib.suppress(ValueError):
                a, b, c = (_parse_cif_float(cvals[f"_cell.length_{k}"]) for k in ("a", "b", "c"))
                alpha, beta, gamma = (
                    _parse_cif_float(cvals.get(f"_cell.angle_{k}", "90.0"))
                    for k in ("alpha", "beta", "gamma")
                )
                bv = cell_params_to_box_vectors(a, b, c, alpha, beta, gamma)
                if bv is not None:
                    c1 = format_cryst1_from_cell(
                        a, b, c, alpha, beta, gamma,
                        space_group=block_space_group.get(b_idx, "P 1"),
                        z_value=block_z_value.get(b_idx, 1),
                    )
        block_cryst[b_idx] = (c1, bv)

    _log_passthrough_resnames(passthrough_atom_resnames, log)

    if not all_models and extra_models_seen and first_model is not None:
        log.warning(
            f"Input mmCIF contains {1 + len(extra_models_seen)} models; "
            f"only the first model ({first_model[1]}) was parsed (use --all-models to process every model)."
        )

    if not model_order:
        c0, bv0 = block_cryst.get(0, (None, None))
        return [_ModelBuilder(is_cif=True, log=log).assemble(c0, bv0, chain_break_cutoff=chain_break_cutoff, log=log)]

    out_systems: list[System] = []
    for m_key in model_order:
        mb = model_builders[m_key]
        mb.finalize()
        c_b, bv_b = block_cryst.get(m_key[0], (None, None))
        out_systems.append(
            mb.assemble(
                c_b, bv_b.copy() if bv_b is not None else None,
                chain_break_cutoff=chain_break_cutoff, log=log,
            )
        )
    return out_systems


def system_from_cif_path(
    cif_path: Path | str,
    logger: Logger | None = None,
    *,
    chain_break_cutoff: float = _DEFAULT_CA_CHAIN_BREAK_THRESHOLD,
) -> System:
    return systems_from_cif_path(
        cif_path, logger=logger, all_models=False, chain_break_cutoff=chain_break_cutoff
    )[0]


def load_systems_from_path(
    path: Path | str,
    logger: Logger | None = None,
    *,
    all_models: bool = True,
    chain_break_cutoff: float = _DEFAULT_CA_CHAIN_BREAK_THRESHOLD,
) -> list[System]:
    """Load one or all MODEL frames from a PDB or mmCIF file (supports .gz)."""
    in_path = Path(path)
    fmt = _structure_format_from_path(in_path)
    if fmt == "pdb":
        return systems_from_pdb_path(
            in_path, logger=logger, all_models=all_models, chain_break_cutoff=chain_break_cutoff
        )
    if fmt == "cif":
        return systems_from_cif_path(
            in_path, logger=logger, all_models=all_models, chain_break_cutoff=chain_break_cutoff
        )
    raise InputFormatError(
        f"Unsupported input file format: '{in_path}'. Expected '.pdb', '.cif', '.pdb.gz', or '.cif.gz'."
    )


def chain_id_generator() -> Iterator[str]:
    chars = string.ascii_uppercase + string.ascii_lowercase + string.digits
    for length in itertools.count(1):
        for combo in itertools.product(chars, repeat=length):
            yield "".join(combo)


def _format_pdb_resnum(res_num: int) -> str:
    """Format a 4-column PDB residue sequence number using Hybrid-36 beyond 9999."""
    if -999 <= res_num <= 9999:
        return f"{res_num:>4}"
    if res_num > 9999:
        encoded = _encode_hybrid36(res_num, 4)
        if encoded is not None:
            return encoded
        return f"{((res_num - 1) % 9999) + 1:>4}"
    return f"{-(((-res_num - 1) % 999) + 1):>4}"


def _format_pdb_serial(atom_id: int) -> str:
    """Format a 5-column PDB atom serial (1-indexed) using Hybrid-36 beyond 99999."""
    serial = atom_id + 1
    if 1 <= serial <= 99999:
        return f"{serial:>5}"
    if serial >= 100000:
        encoded = _encode_hybrid36(serial, 5)
        if encoded is not None:
            return encoded
    return f"{((serial - 1) % 99999) + 1:>5}"


def _format_pdb_atom_name(atom_name: str, element: str) -> str:
    """Format PDB columns 13-16 per wwPDB v3.30 alignment rules."""
    if len(atom_name) >= 4 or len(element) == 2:
        return f"{atom_name[:4]:<4}"
    return f" {atom_name:<3}"


def _format_pdb_coord(val: float) -> str:
    """Format a PDB coordinate into an 8-char field cleanly."""
    if not math.isfinite(val) or val < -9999999.0 or val > 99999999.0:
        raise OutputFormatError(
            f"Coordinate value {val!r} cannot be represented in 8-character PDB fixed-width format."
        )
    for lo, hi, fmt in ((-999.999, 9999.999, ">8.3f"), (-9999.99, 99999.99, ">8.2f"), (-99999.9, 999999.9, ">8.1f")):
        if lo <= val <= hi and len(s := format(val, fmt)) == 8:
            return s
    s = f"{val:>8.0f}"
    if len(s) != 8:
        raise OutputFormatError(f"Coordinate value {val!r} overflows 8-character PDB fixed-width format.")
    return s


def _format_pdb_float6(val: float, default: float = 0.0) -> str:
    """Format a PDB occupancy or B-factor into a 6-char field cleanly."""
    v = float(val) if math.isfinite(val) else default
    for fmt in ("6.2f", "6.1f", "6.0f"):
        s = format(v, fmt)
        if len(s) == 6:
            return s
    if v >= 999999.0:
        return "999999"
    if v <= -99999.0:
        return "-99999"
    return f"{v:>6.0f}"[:6]


@dataclasses.dataclass(slots=True)
class _WriterArrays:
    n_res: int
    atom_passthrough_buckets: dict[int, list[HetatmRecord]]
    trailing_hetatms: list[HetatmRecord]
    chain_changed: NDArray[np.bool_]
    within_chain_res_ids: list[int]
    fallback_chains: list[str]
    residue_names: list[str]
    heavy_finite: NDArray[np.bool_]
    hydro_finite: NDArray[np.bool_]
    heavy_occs: NDArray[np.float32]
    heavy_bfacs: NDArray[np.float32]
    hydro_bfacs: NDArray[np.float32]


def _prepare_writer_arrays(system: System) -> _WriterArrays:
    n_res = len(system)
    atom_passthrough_buckets: dict[int, list[HetatmRecord]] = {}
    trailing_hetatms: list[HetatmRecord] = []
    if system.hetatm_records:
        for rec in system.hetatm_records:
            if (
                rec.record_type == "ATOM"
                and rec.before_residue_idx is not None
                and 0 <= rec.before_residue_idx <= n_res
            ):
                atom_passthrough_buckets.setdefault(rec.before_residue_idx, []).append(rec)
            else:
                trailing_hetatms.append(rec)

    chain_changed = np.zeros(n_res, dtype=bool)
    within_chain_res_ids: list[int] = []
    fallback_chains: list[str] = []
    residue_names: list[str] = []

    if n_res > 0:
        if n_res > 1:
            chain_changed[1:] = system.chain_ids[1:] != system.chain_ids[:-1]
        chain_names_gen = chain_id_generator()
        fb_chain = next(chain_names_gen)
        res_in_chain = 1
        for idx in range(n_res):
            if chain_changed[idx]:
                fb_chain = next(chain_names_gen)
                res_in_chain = 1
            within_chain_res_ids.append(res_in_chain)
            fallback_chains.append(fb_chain)
            res_in_chain += 1

        prots = system.protonation_states
        rtypes = system.residue_types
        if prots is None:
            residue_names = [RESIDUE_TYPE_DECODER[int(rt)] for rt in rtypes]
        else:
            for idx in range(n_res):
                prot = str(prots[idx] or "").strip().upper()
                residue_names.append(
                    prot
                    if prot in PROTONATION_OUTPUT_NAMES
                    else RESIDUE_TYPE_DECODER[int(rtypes[idx])]
                )

    hb = system.heavy_b_factors
    yb = system.hydrogen_b_factors
    ho = system.heavy_occupancies
    if hb is not None and n_res > 0:
        ca_bfacs = np.where(np.isfinite(hb[:, _CA_SLOT]), hb[:, _CA_SLOT], np.float32(0.0))
        heavy_bfacs = np.where(np.isfinite(hb), hb, ca_bfacs[:, None])
    else:
        ca_bfacs = np.zeros(n_res, dtype=np.float32)
        heavy_bfacs = np.zeros((n_res, NUM_HEAVY_SLOTS), dtype=np.float32)
    hydro_bfacs = (
        np.where(np.isfinite(yb), yb, ca_bfacs[:, None])
        if (yb is not None and n_res > 0)
        else np.broadcast_to(ca_bfacs[:, None], (n_res, NUM_HYDROGEN_SLOTS))
    )
    heavy_occs = (
        np.where(np.isfinite(ho), ho, np.float32(1.0))
        if (ho is not None and n_res > 0)
        else np.ones((n_res, NUM_HEAVY_SLOTS), dtype=np.float32)
    )

    return _WriterArrays(
        n_res=n_res,
        atom_passthrough_buckets=atom_passthrough_buckets,
        trailing_hetatms=trailing_hetatms,
        chain_changed=chain_changed,
        within_chain_res_ids=within_chain_res_ids,
        fallback_chains=fallback_chains,
        residue_names=residue_names,
        heavy_finite=np.asarray(np.isfinite(system.heavy_coordinates).all(axis=-1), dtype=bool),
        hydro_finite=np.asarray(np.isfinite(system.hydrogen_coordinates).all(axis=-1), dtype=bool),
        heavy_occs=heavy_occs,
        heavy_bfacs=heavy_bfacs,
        hydro_bfacs=hydro_bfacs,
    )


def _make_line_emitter(stream: TextIO) -> tuple[list[str], Callable[[str], None]]:
    buf: list[str] = []

    def _emit(line: str) -> None:
        buf.append(line)
        if len(buf) >= 4096:
            stream.write("".join(buf))
            buf.clear()

    return buf, _emit


def _write_pdb_body(
    pdb: TextIO,
    system: System,
    *,
    write_cryst1: bool = True,
    write_end: bool = True,
) -> None:
    buf, _emit = _make_line_emitter(pdb)
    if write_cryst1:
        cryst1_line = system.cryst1
        if cryst1_line is None and system.box_vectors is not None:
            params = box_vectors_to_cell_params(system.box_vectors)
            if params is not None:
                cryst1_line = format_cryst1_from_cell(*params)
        if cryst1_line is not None:
            _emit(f"{cryst1_line.rstrip()}\n")

    prep = _prepare_writer_arrays(system)
    n_res = prep.n_res
    atom_id = 0
    just_wrote_ter = False
    warned_long_resnames: set[str] = set()

    def _emit_passthrough_rec(rec: HetatmRecord) -> None:
        nonlocal atom_id, just_wrote_ter
        serial_fmt = _format_pdb_serial(atom_id)
        res_num_fmt = _format_pdb_resnum(int(rec.res_num))
        chain_char = rec.chain_name[0] if rec.chain_name else " "
        ins_char = rec.ins_code[0] if rec.ins_code else " "
        alt_char = rec.alt_loc[0] if rec.alt_loc else " "
        elem_str = (rec.element or (rec.atom_name[0] if rec.atom_name else " "))[:2]
        charge_str = (rec.charge or "")[:2]
        atom_field = _format_pdb_atom_name(rec.atom_name, elem_str)
        rec_tag = "ATOM  " if rec.record_type == "ATOM" else "HETATM"
        raw_res_stripped = rec.res_name.strip()
        res_name_3 = raw_res_stripped[:3]
        if len(raw_res_stripped) > 3 and raw_res_stripped not in warned_long_resnames:
            warned_long_resnames.add(raw_res_stripped)
            _LOGGER.warning(
                f"Truncating residue name {raw_res_stripped!r} to {res_name_3!r} for 3-character PDB format."
            )
        _emit(
            f"{rec_tag}{serial_fmt} {atom_field}{alt_char}{res_name_3:<3} "
            f"{chain_char}{res_num_fmt:>4}{ins_char}   "
            f"{_format_pdb_coord(rec.x)}{_format_pdb_coord(rec.y)}{_format_pdb_coord(rec.z)}"
            f"{_format_pdb_float6(rec.occupancy, 1.0)}{_format_pdb_float6(rec.b_factor, 0.0)}          "
            f"{elem_str:>2}{charge_str:<2}\n"
        )
        atom_id += 1
        just_wrote_ter = False

    def _emit_atom_bucket(bucket: list[HetatmRecord], *, chain_changed: bool) -> None:
        nonlocal just_wrote_ter
        ter_emitted = just_wrote_ter
        for rec in bucket:
            if rec.ter_before and atom_id > 0 and not just_wrote_ter:
                _emit("TER\n")
                just_wrote_ter = True
                ter_emitted = True
            _emit_passthrough_rec(rec)
            if rec.ter_after:
                _emit("TER\n")
                just_wrote_ter = True
                ter_emitted = True
        if chain_changed and not ter_emitted and not just_wrote_ter and atom_id > 0:
            _emit("TER\n")
            just_wrote_ter = True

    sys_chains = system.chain_names
    sys_resnums = system.residue_numbers
    sys_inscodes = system.insertion_codes
    for idx in range(n_res):
        chain_changed = bool(prep.chain_changed[idx])
        bucket = prep.atom_passthrough_buckets.get(idx)
        if bucket:
            _emit_atom_bucket(bucket, chain_changed=chain_changed)
        elif chain_changed and not just_wrote_ter and atom_id > 0:
            _emit("TER\n")
            just_wrote_ter = True

        residue_type = int(system.residue_types[idx])
        residue_name = prep.residue_names[idx]
        if sys_chains is not None:
            raw_chain = str(sys_chains[idx])
            chain_char = raw_chain[0] if raw_chain else " "
        else:
            chain_char = prep.fallback_chains[idx][0]

        res_num_fmt = _format_pdb_resnum(
            int(sys_resnums[idx]) if sys_resnums is not None else prep.within_chain_res_ids[idx]
        )
        ins_char = str(sys_inscodes[idx])[0] if (sys_inscodes is not None and sys_inscodes[idx]) else " "

        for decoder, coords_arr, fin_arr, occ_arr, bfac_arr, fixed_elem in (
            (HEAVY_ATOM_TYPE_DECODER[residue_type], system.heavy_coordinates[idx], prep.heavy_finite[idx], prep.heavy_occs[idx], prep.heavy_bfacs[idx], None),
            (HYDROGEN_ATOM_TYPE_DECODER[residue_type], system.hydrogen_coordinates[idx], prep.hydro_finite[idx], None, prep.hydro_bfacs[idx], "H"),
        ):
            for atom_type, atom_name in enumerate(decoder):
                if not fin_arr[atom_type]:
                    continue
                coords = coords_arr[atom_type]
                elem = fixed_elem or atom_name[0]
                occ_str = _format_pdb_float6(float(occ_arr[atom_type]), 1.0) if occ_arr is not None else "  1.00"
                _emit(
                    f"ATOM  {_format_pdb_serial(atom_id)} {_format_pdb_atom_name(atom_name, elem)} {residue_name:<3} "
                    f"{chain_char}{res_num_fmt:>4}{ins_char}   "
                    f"{_format_pdb_coord(float(coords[0]))}{_format_pdb_coord(float(coords[1]))}{_format_pdb_coord(float(coords[2]))}"
                    f"{occ_str}{_format_pdb_float6(float(bfac_arr[atom_type]), 0.0)}          {elem:>2}  \n"
                )
                atom_id += 1
                just_wrote_ter = False

    trailing_atom_bucket = prep.atom_passthrough_buckets.get(n_res)
    if trailing_atom_bucket:
        _emit_atom_bucket(trailing_atom_bucket, chain_changed=False)
    elif n_res > 0 and not just_wrote_ter:
        _emit("TER\n")

    for rec in prep.trailing_hetatms:
        _emit_passthrough_rec(rec)

    if write_end:
        _emit("END\n")

    if buf:
        pdb.write("".join(buf))
        buf.clear()


def system_to_pdb_string(system: System) -> str:
    buf = io.StringIO()
    _write_pdb_body(buf, system, write_cryst1=True, write_end=True)
    return buf.getvalue()


def write_pdb_from_system(pdb_path: Path | str, system: System) -> None:
    path = Path(pdb_path)
    with _open_write(path) as pdb:
        _write_pdb_body(pdb, system, write_cryst1=True, write_end=True)


def write_pdb_models(pdb_path: Path | str, systems: Sequence[System]) -> None:
    """Write one or more System frames as a multi-MODEL PDB (or .pdb.gz) file."""
    path = Path(pdb_path)
    if len(systems) == 1:
        write_pdb_from_system(path, systems[0])
        return
    with _open_write(path) as pdb:
        for model_idx, sys_frame in enumerate(systems, start=1):
            pdb.write(f"MODEL     {model_idx:>4}\n")
            _write_pdb_body(pdb, sys_frame, write_cryst1=True, write_end=False)
            pdb.write("ENDMDL\n")
        pdb.write("END\n")


_CIF_ATOM_SITE_HEADER: Final[str] = "loop_\n" + "".join(
    f"_atom_site.{c}\n"
    for c in (
        "group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id",
        "label_comp_id", "label_asym_id", "label_entity_id", "label_seq_id",
        "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy",
        "B_iso_or_equiv", "Cartn_x_esd", "Cartn_y_esd", "Cartn_z_esd",
        "occupancy_esd", "B_iso_or_equiv_esd", "pdbx_formal_charge",
        "auth_seq_id", "auth_comp_id", "auth_asym_id", "auth_atom_id",
        "pdbx_PDB_model_num",
    )
)


def _write_cif_header(cif: TextIO, system: System) -> None:
    cif.write("data_cgback\n")
    cell_tuple, space_group, z_value = None, "P 1", 1
    if system.cryst1 is not None:
        parsed = parse_cryst1_params(system.cryst1)
        if parsed is not None and cell_params_to_box_vectors(*parsed[:6]) is not None:
            cell_tuple, space_group, z_value = parsed[:6], parsed[6], parsed[7]
    if cell_tuple is None and system.box_vectors is not None:
        cell_tuple = box_vectors_to_cell_params(system.box_vectors)

    if cell_tuple is not None:
        a, b, c, alpha, beta, gamma = cell_tuple
        cif.write(
            f"_cell.length_a           {a:.3f}\n_cell.length_b           {b:.3f}\n"
            f"_cell.length_c           {c:.3f}\n_cell.angle_alpha        {alpha:.2f}\n"
            f"_cell.angle_beta         {beta:.2f}\n_cell.angle_gamma        {gamma:.2f}\n"
            f"_cell.Z_PDB              {z_value}\n"
            f"_symmetry.space_group_name_H-M {_format_cif_field(space_group)}\n#\n"
        )
    cif.write(_CIF_ATOM_SITE_HEADER)


def _write_cif_model_rows(
    cif: TextIO,
    system: System,
    *,
    model_num: int,
    atom_id_start: int = 0,
) -> int:
    buf, _emit = _make_line_emitter(cif)
    prep = _prepare_writer_arrays(system)
    n_res = prep.n_res
    label_chain_gen = chain_id_generator()
    atom_id = atom_id_start
    used_label_chains: set[str] = set()

    def _alloc_label_chain(preferred: str) -> str:
        if (
            preferred
            and preferred != "."
            and preferred == _format_cif_field(preferred)
            and preferred not in used_label_chains
        ):
            used_label_chains.add(preferred)
            return preferred
        while True:
            cand = next(label_chain_gen)
            if cand not in used_label_chains:
                used_label_chains.add(cand)
                return cand

    def _norm_chain_val(raw_str: str) -> str:
        return raw_str if (raw_str and not raw_str.strip()) else raw_str.strip()

    poly_label_chains: list[str] = []
    poly_raw_chains: list[str] = []
    poly_auth_chains_fmt: list[str] = []
    cur_lbl = ""
    sys_chains = system.chain_names
    for idx in range(n_res):
        if sys_chains is not None:
            raw_chain_val = _norm_chain_val(str(sys_chains[idx]))
            auth_chain_c = _format_cif_field(raw_chain_val)
            preferred_lbl = raw_chain_val.strip()
        else:
            raw_chain_val = prep.fallback_chains[idx]
            auth_chain_c = raw_chain_val
            preferred_lbl = raw_chain_val
        if idx == 0 or prep.chain_changed[idx]:
            cur_lbl = _alloc_label_chain(preferred_lbl)
        poly_label_chains.append(cur_lbl)
        poly_raw_chains.append(raw_chain_val)
        poly_auth_chains_fmt.append(auth_chain_c)

    def _emit_cif_hetatm(rec: HetatmRecord, label_asym: str) -> None:
        nonlocal atom_id
        if not (math.isfinite(rec.x) and math.isfinite(rec.y) and math.isfinite(rec.z)):
            raise OutputFormatError(
                f"Non-finite coordinates in HetatmRecord {rec.res_name}:{rec.atom_name}."
            )
        occ = float(rec.occupancy) if math.isfinite(rec.occupancy) else 1.0
        bfac = float(rec.b_factor) if math.isfinite(rec.b_factor) else 0.0
        elem_raw = rec.element.strip() or (
            rec.atom_name.strip()[0] if rec.atom_name.strip() else "X"
        )
        elem = _format_cif_field(elem_raw)
        alt_c = _format_cif_field(rec.alt_loc.strip())
        atom_name_c = _format_cif_field(rec.atom_name.strip())
        res_name_c = _format_cif_field(rec.res_name.strip())
        chain_val = _norm_chain_val(rec.chain_name)
        chain_c = _format_cif_field(chain_val)
        ins_c = _format_cif_field(rec.ins_code.strip())
        charge_c = _format_cif_field(rec.charge.strip())
        group_tag = "ATOM  " if rec.record_type == "ATOM" else "HETATM"
        _emit(
            f"{group_tag} {(atom_id + 1):>5} {elem:<3} {atom_name_c:<4} {alt_c} "
            f"{res_name_c:<4} {label_asym:<1} ?     . {ins_c} "
            f"{rec.x:10.4f} {rec.y:10.4f} {rec.z:10.4f} "
            f"{occ:5.2f} {bfac:5.2f}  ?  ?  ?  ?  ?  {charge_c}  "
            f"{int(rec.res_num):>5} {res_name_c:<4} {chain_c:<1} "
            f"{atom_name_c:>4} {model_num:>5}\n"
        )
        atom_id += 1

    def _emit_cif_atom_bucket(bucket: list[HetatmRecord], idx: int) -> None:
        segments: list[list[HetatmRecord]] = []
        for rec in bucket:
            r_chain = _norm_chain_val(rec.chain_name)
            if (
                not segments
                or rec.ter_before
                or segments[-1][-1].ter_after
                or r_chain != _norm_chain_val(segments[-1][-1].chain_name)
            ):
                segments.append([rec])
            else:
                segments[-1].append(rec)

        n_seg = len(segments)
        for seg_i, seg in enumerate(segments):
            seg_chain = _norm_chain_val(seg[0].chain_name)
            seg_ter_before = seg[0].ter_before
            seg_ter_after = seg[-1].ter_after
            label_asym: str | None = None

            if (
                seg_i == 0
                and idx > 0
                and not seg_ter_before
                and seg_chain == poly_raw_chains[idx - 1]
                and (
                    seg_ter_after
                    or n_seg > 1
                    or idx == n_res
                    or seg_chain != poly_raw_chains[idx]
                    or poly_label_chains[idx - 1] == poly_label_chains[idx]
                )
            ):
                label_asym = poly_label_chains[idx - 1]

            if (
                label_asym is None
                and seg_i == n_seg - 1
                and idx < n_res
                and not seg_ter_after
                and seg_chain == poly_raw_chains[idx]
            ):
                label_asym = poly_label_chains[idx]

            if label_asym is None:
                label_asym = _alloc_label_chain(seg_chain.strip())

            for rec in seg:
                _emit_cif_hetatm(rec, label_asym)

    sys_resnums = system.residue_numbers
    sys_inscodes = system.insertion_codes
    for idx in range(n_res):
        bucket = prep.atom_passthrough_buckets.get(idx)
        if bucket:
            _emit_cif_atom_bucket(bucket, idx)

        current_label_chain = poly_label_chains[idx]
        auth_chain_c = poly_auth_chains_fmt[idx]
        residue_type = int(system.residue_types[idx])
        residue_name = prep.residue_names[idx]
        label_seq = prep.within_chain_res_ids[idx]
        auth_seq = int(sys_resnums[idx]) if sys_resnums is not None else label_seq
        ins_c = (
            _format_cif_field(str(sys_inscodes[idx]).strip())
            if (sys_inscodes is not None and sys_inscodes[idx])
            else "."
        )

        for decoder, coords_arr, fin_arr, occ_arr, bfac_arr, fixed_elem in (
            (HEAVY_ATOM_TYPE_DECODER[residue_type], system.heavy_coordinates[idx], prep.heavy_finite[idx], prep.heavy_occs[idx], prep.heavy_bfacs[idx], None),
            (HYDROGEN_ATOM_TYPE_DECODER[residue_type], system.hydrogen_coordinates[idx], prep.hydro_finite[idx], None, prep.hydro_bfacs[idx], "H"),
        ):
            for atom_type, atom_name in enumerate(decoder):
                if not fin_arr[atom_type]:
                    continue
                coords = coords_arr[atom_type]
                elem = fixed_elem or atom_name[0]
                occ_val = float(occ_arr[atom_type]) if occ_arr is not None else 1.0
                _emit(
                    f"ATOM  {(atom_id + 1):>5} {elem:<3} {atom_name:<4} . "
                    f"{residue_name:<4} {current_label_chain:<1} ? {label_seq:>5} {ins_c} "
                    f"{float(coords[0]):10.4f} {float(coords[1]):10.4f} {float(coords[2]):10.4f} "
                    f"{occ_val:5.2f} {float(bfac_arr[atom_type]):5.2f}  ?  ?  ?  ?  ?  .  "
                    f"{auth_seq:>5} {residue_name:<4} {auth_chain_c:<1} {atom_name:>4} {model_num:>5}\n"
                )
                atom_id += 1

    trailing_atom_bucket = prep.atom_passthrough_buckets.get(n_res)
    if trailing_atom_bucket:
        _emit_cif_atom_bucket(trailing_atom_bucket, n_res)

    het_label_chain_map: dict[tuple[str, str], str] = {}
    for rec in prep.trailing_hetatms:
        chain_val = _norm_chain_val(rec.chain_name)
        chain_c = _format_cif_field(chain_val)
        is_water = rec.res_name.strip().upper() in ("HOH", "WAT", "DOD", "H2O")
        het_key = (f"{rec.record_type}:W" if is_water else rec.record_type, chain_c)
        het_label_chain = het_label_chain_map.get(het_key)
        if het_label_chain is None:
            het_label_chain = _alloc_label_chain(chain_val.strip())
            het_label_chain_map[het_key] = het_label_chain
        _emit_cif_hetatm(rec, het_label_chain)

    if buf:
        cif.write("".join(buf))
        buf.clear()

    return atom_id


def system_to_cif_string(system: System) -> str:
    buf = io.StringIO()
    _write_cif_header(buf, system)
    _write_cif_model_rows(buf, system, model_num=1, atom_id_start=0)
    return buf.getvalue()


def write_cif_from_system(cif_path: Path | str, system: System) -> None:
    write_cif_models(cif_path, [system])


def write_cif_models(cif_path: Path | str, systems: Sequence[System]) -> None:
    """Write one or more System frames as a multi-model mmCIF (or .cif.gz) file."""
    with _open_write(Path(cif_path)) as cif:
        if not systems:
            cif.write("data_cgback\n")
            return
        _write_cif_header(cif, systems[0])
        atom_id = 0
        for model_num, sys_frame in enumerate(systems, start=1):
            atom_id = _write_cif_model_rows(cif, sys_frame, model_num=model_num, atom_id_start=atom_id)


def write_systems_to_path(path: Path | str, systems: Sequence[System] | System) -> Path:
    """Write a System or sequence of System frames to a PDB or mmCIF file (supports .gz)."""
    out_path = Path(path)
    fmt = _structure_format_from_path(out_path)
    if fmt is None:
        raise OutputFormatError(
            f"Unsupported output file format: '{out_path}'. Expected '.pdb', '.cif', '.pdb.gz', or '.cif.gz'."
        )
    frames = [systems] if isinstance(systems, System) else systems
    (write_pdb_models if fmt == "pdb" else write_cif_models)(out_path, frames)
    return out_path
