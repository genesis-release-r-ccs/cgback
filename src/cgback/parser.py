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
from collections.abc import Iterable, Iterator, Sequence
from collections.abc import Set as AbstractSet
from logging import Logger
from pathlib import Path
from typing import TextIO

import numpy as np
from numpy.typing import NDArray

from cgback.exceptions import InputFileError, OutputFormatError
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
    "ALTERNATIVE_HEAVY_ATOM_NAME",
    "ALTERNATIVE_HYDROGEN_ATOM_NAME",
    "ALTERNATIVE_RESIDUE_NAME",
    "BACKBONE_ATOM_TYPE_DECODER",
    "BACKBONE_ATOM_TYPE_ENCODER",
    "HEAVY_ATOM_ELEMENTS",
    "HEAVY_ATOM_TYPE_DECODER",
    "HEAVY_ATOM_TYPE_ENCODER",
    "HYDROGEN_ATOM_ELEMENTS",
    "HYDROGEN_ATOM_TYPE_DECODER",
    "HYDROGEN_ATOM_TYPE_ENCODER",
    "LOC_TYPE_DECODER",
    "LOC_TYPE_ENCODER",
    "NUM_HEAVY_SLOTS",
    "NUM_HYDROGEN_SLOTS",
    "RESIDUE_TYPE_123",
    "RESIDUE_TYPE_321",
    "RESIDUE_TYPE_DECODER",
    "RESIDUE_TYPE_ENCODER",
    "chain_id_generator",
    "determine_heavy_mask",
    "determine_hydrogen_mask",
    "determine_loc_types",
    "make_intermediate_path",
    "system_from_cif_path",
    "system_from_pdb_path",
    "system_to_cif_string",
    "system_to_pdb_string",
    "systems_from_cif_path",
    "systems_from_pdb_path",
    "write_cif_from_system",
    "write_cif_models",
    "write_pdb_from_system",
    "write_pdb_models",
]

_LOGGER = logging.getLogger(__name__)
_DEFAULT_CA_CHAIN_BREAK_THRESHOLD = 4.5
_CA_SLOT = BACKBONE_ATOM_TYPE_ENCODER["CA"]
_NON_HYDROGEN_H_ELEMENTS = frozenset({"HG", "HE", "HF", "HO", "HS"})
_BASE36_UPPER = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_BASE36_LOWER = "0123456789abcdefghijklmnopqrstuvwxyz"
_CIF_ESD_RE = re.compile(r"\(\d+\)$")


@dataclasses.dataclass
class _ParsedResidue:
    raw_chain: str
    label_chain: str
    res_num: int
    ins_code: str
    res_type: int
    res_name: str
    protonation: str
    initial_chain_id: int
    heavy_coords: NDArray[np.float32]
    hydrogen_coords: NDArray[np.float32]
    heavy_b_factors: NDArray[np.float32]
    hydrogen_b_factors: NDArray[np.float32]
    heavy_occupancies: NDArray[np.float32]
    heavy_alt_rank: dict[int, tuple[int, str]]
    h_alt_rank: dict[int, tuple[int, str]]
    res_alt_rank: tuple[int, str]
    ter_after: bool = False


def _is_gzip_path(path: Path) -> bool:
    return path.suffix.lower() == ".gz"


def _open_read(path: Path) -> TextIO:
    if _is_gzip_path(path):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def _open_write(path: Path) -> TextIO:
    if _is_gzip_path(path):
        return gzip.open(path, "wt", encoding="utf-8", newline="\n")
    return open(path, "w", encoding="utf-8", newline="\n")


def make_intermediate_path(output_path: str | Path, suffix: str) -> Path:
    path = Path(output_path)
    if not suffix:
        return path
    if _is_gzip_path(path) and len(path.suffixes) >= 2:
        inner_ext = path.suffixes[-2]
        base_stem = path.name[: -(len(inner_ext) + len(path.suffix))]
        return path.with_name(f"{base_stem}_{suffix}{inner_ext}{path.suffix}")
    return path.with_name(f"{path.stem}_{suffix}{path.suffix}")


def _parse_pdb_int(raw: str, default: int = 0) -> int:
    """Parse decimal or Hybrid-36 PDB serial / residue number strings."""
    s = raw.strip()
    if not s:
        return default
    try:
        return int(s)
    except ValueError:
        pass
    # Hybrid-36 decoding (4-char residue sequence or 5-char atom serial)
    first = s[0]
    width = len(s)
    if width == 4:
        if "A" <= first <= "Z":
            val = 0
            for ch in s:
                idx = _BASE36_UPPER.find(ch)
                if idx < 0:
                    raise ValueError(f"Invalid residue number: {raw!r}")
                val = val * 36 + idx
            return val - 10 * (36**3) + 10000
        if "a" <= first <= "z":
            val = 0
            for ch in s:
                idx = _BASE36_LOWER.find(ch)
                if idx < 0:
                    raise ValueError(f"Invalid residue number: {raw!r}")
                val = val * 36 + idx
            return val - 10 * (36**3) + 10000 + 26 * (36**3)
    if width == 5:
        if "A" <= first <= "Z":
            val = 0
            for ch in s:
                idx = _BASE36_UPPER.find(ch)
                if idx < 0:
                    raise ValueError(f"Invalid atom serial: {raw!r}")
                val = val * 36 + idx
            return val - 10 * (36**4) + 100000
        if "a" <= first <= "z":
            val = 0
            for ch in s:
                idx = _BASE36_LOWER.find(ch)
                if idx < 0:
                    raise ValueError(f"Invalid atom serial: {raw!r}")
                val = val * 36 + idx
            return val - 10 * (36**4) + 100000 + 26 * (36**4)
    raise ValueError(f"Invalid integer field: {raw!r}")


def determine_loc_types(chain_ids: NDArray[np.uint32]) -> NDArray[np.uint8]:
    num_residues = len(chain_ids)
    if num_residues == 0:
        return np.empty(0, dtype=np.uint8)

    loc_types = np.full(num_residues, LOC_TYPE_ENCODER["MIDDLE"], dtype=np.uint8)
    is_nter = np.zeros(num_residues, dtype=bool)
    is_cter = np.zeros(num_residues, dtype=bool)
    is_nter[0] = True
    is_cter[-1] = True
    if num_residues > 1:
        breaks = chain_ids[1:] != chain_ids[:-1]
        is_nter[1:] = breaks
        is_cter[:-1] = breaks
    loc_types[is_nter] |= LOC_TYPE_ENCODER["NTER"]
    loc_types[is_cter] |= LOC_TYPE_ENCODER["CTER"]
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
    num_residues = len(residue_types)
    if num_residues == 0:
        return np.empty(0, dtype=bool)
    heavy_mask = np.zeros(num_residues, dtype=bool)
    for residue in range(num_residues):
        num_atoms = len(HEAVY_ATOM_TYPE_DECODER[int(residue_types[residue])])
        coords = heavy_coordinates[residue]
        if not np.isfinite(coords[0:4]).all() or num_atoms > 5 and not np.isfinite(coords[5:num_atoms]).all():
            heavy_mask[residue] = True
    return heavy_mask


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
    for residue in range(num_residues):
        res_type = int(residue_types[residue])
        num_atoms = len(HYDROGEN_ATOM_TYPE_DECODER[res_type])
        residue_name = RESIDUE_TYPE_DECODER[res_type]
        coords = hydrogen_coordinates[residue]
        is_nter = (int(loc_types[residue]) & nter_flag) == nter_flag
        is_ace_capped = is_nter and residue in ace_c_idx
        prot = (
            str(protonation_states[residue] or "").strip().upper()
            if protonation_states is not None
            else ""
        )

        if residue_name == "HIS":
            if is_nter and not is_ace_capped:
                missing_core = (
                    not np.isfinite(coords[0:3]).all()
                    or not np.isfinite(coords[4:7]).all()
                    or not np.isfinite(coords[8:10]).all()
                )
            else:
                missing_core = (
                    not np.isfinite(coords[3:7]).all()
                    or not np.isfinite(coords[8:10]).all()
                )
            if prot == "HIP":
                missing_ring_nh = not np.isfinite(coords[7]).all() or not np.isfinite(coords[10]).all()
            elif prot == "HID":
                missing_ring_nh = not np.isfinite(coords[7]).all()
            elif prot == "HIE":
                missing_ring_nh = not np.isfinite(coords[10]).all()
            else:
                missing_ring_nh = (
                    not np.isfinite(coords[7]).all() and not np.isfinite(coords[10]).all()
                )
            hydrogen_mask[residue] = missing_core or missing_ring_nh
        elif residue_name == "PRO":
            start = 0 if (is_nter and not is_ace_capped) else 2
            hydrogen_mask[residue] = not np.isfinite(coords[start:num_atoms]).all()
        elif residue_name == "LYS" and prot == "LYN":
            if is_nter and not is_ace_capped:
                missing_base = (
                    not np.isfinite(coords[0:3]).all()
                    or not np.isfinite(coords[4:13]).all()
                )
            else:
                missing_base = not np.isfinite(coords[3:13]).all()
            has_hz = bool(
                np.isfinite(coords[13:15]).all() or np.isfinite(coords[14:16]).all()
            )
            hydrogen_mask[residue] = missing_base or not has_hz
        else:
            if residue_name == "CYS" and (residue in disulfide_set or prot in ("CYX", "CYM")):
                end = 7
            elif residue_name == "ASP":
                end = 8 if (prot == "ASH" or np.isfinite(coords[7]).all()) else 7
            elif residue_name == "GLU":
                end = 10 if (prot == "GLH" or np.isfinite(coords[9]).all()) else 9
            else:
                end = num_atoms

            if is_nter and not is_ace_capped:
                hydrogen_mask[residue] = (
                    not np.isfinite(coords[0:3]).all() or not np.isfinite(coords[4:end]).all()
                )
            else:
                hydrogen_mask[residue] = not np.isfinite(coords[3:end]).all()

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


def _insert_atom(
    res: _ParsedResidue,
    atom_name: str,
    alt_loc: str,
    x: float,
    y: float,
    z: float,
    occupancy: float,
    b_factor: float,
    element: str,
    res_idx: int,
    log: Logger,
) -> None:
    rank = _altloc_rank(alt_loc)
    res_name = res.res_name

    # Check if this atom is hydrogen (including digit-prefixed PDB v2.3 & deuterium)
    is_h = False
    if _is_hydrogen_atom(atom_name, element, is_polymer=True):
        # Ensure we don't misclassify heavy atoms starting with D (none in standard AA, all C/N/O/S)
        norm_h = normalize_hydrogen_atom_name(res_name, atom_name)
        if norm_h in HYDROGEN_ATOM_TYPE_ENCODER[res_name] or atom_name.lstrip("0123456789").upper().startswith("H"):
            is_h = True

    if is_h:
        new_atom_name = normalize_hydrogen_atom_name(res_name, atom_name)
        if new_atom_name != atom_name:
            log.warning(f"Renaming {atom_name} to {new_atom_name} in {res_name}:{res_idx}")
            atom_name = new_atom_name
        atom_type = HYDROGEN_ATOM_TYPE_ENCODER[res_name].get(atom_name)
        if atom_type is None:
            log.warning(f"Unknown atom name: {atom_name} in {res_name}:{res_idx}")
            return
        prev_rank = res.h_alt_rank.get(atom_type)
        if prev_rank is None or rank < prev_rank:
            res.h_alt_rank[atom_type] = rank
            res.hydrogen_coords[atom_type, 0] = x
            res.hydrogen_coords[atom_type, 1] = y
            res.hydrogen_coords[atom_type, 2] = z
            res.hydrogen_b_factors[atom_type] = b_factor
    else:
        new_atom_name = ALTERNATIVE_HEAVY_ATOM_NAME[res_name].get(atom_name, atom_name)
        if new_atom_name != atom_name:
            log.warning(f"Renaming {atom_name} to {new_atom_name} in {res_name}:{res_idx}")
            atom_name = new_atom_name
        atom_type = HEAVY_ATOM_TYPE_ENCODER[res_name].get(atom_name)
        if atom_type is None:
            log.warning(f"Unknown atom name: {atom_name} in {res_name}:{res_idx}")
            return
        prev_rank = res.heavy_alt_rank.get(atom_type)
        if prev_rank is None or rank < prev_rank:
            res.heavy_alt_rank[atom_type] = rank
            res.heavy_coords[atom_type, 0] = x
            res.heavy_coords[atom_type, 1] = y
            res.heavy_coords[atom_type, 2] = z
            res.heavy_b_factors[atom_type] = b_factor
            res.heavy_occupancies[atom_type] = occupancy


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


def _assemble_system(
    residues: list[_ParsedResidue],
    cryst1: str | None,
    box_vectors: NDArray[np.float64] | None,
    hetatm_records: list[HetatmRecord],
    *,
    chain_break_cutoff: float = _DEFAULT_CA_CHAIN_BREAK_THRESHOLD,
    log: Logger = _LOGGER,
) -> System:
    num_residues = len(residues)
    if box_vectors is None and cryst1 is not None:
        box_vectors = parse_cryst1_box(cryst1)

    chain_ids: NDArray[np.uint32]
    residue_types: NDArray[np.uint8]
    heavy_coordinates: NDArray[np.float32]
    hydrogen_coordinates: NDArray[np.float32]
    heavy_b_factors: NDArray[np.float32]
    hydrogen_b_factors: NDArray[np.float32]
    heavy_occupancies: NDArray[np.float32]
    chain_names: NDArray[np.object_]
    residue_numbers: NDArray[np.int32]
    insertion_codes: NDArray[np.object_]
    ter_after_residue: NDArray[np.bool_]
    protonation_states: NDArray[np.object_]
    is_chain_break_after: NDArray[np.bool_]
    if num_residues == 0:
        chain_ids = np.empty(0, dtype=np.uint32)
        residue_types = np.empty(0, dtype=np.uint8)
        loc_types = determine_loc_types(chain_ids)
        heavy_coordinates = np.empty((0, NUM_HEAVY_SLOTS, 3), dtype=np.float32)
        hydrogen_coordinates = np.empty((0, NUM_HYDROGEN_SLOTS, 3), dtype=np.float32)
        heavy_mask = determine_heavy_mask(residue_types, loc_types, heavy_coordinates)
        hydrogen_mask = determine_hydrogen_mask(residue_types, loc_types, hydrogen_coordinates)
        chain_names = np.empty(0, dtype=object)
        residue_numbers = np.empty(0, dtype=np.int32)
        insertion_codes = np.empty(0, dtype=object)
        ter_after_residue = np.empty(0, dtype=bool)
        protonation_states = np.empty(0, dtype=object)
        heavy_b_factors = np.empty((0, NUM_HEAVY_SLOTS), dtype=np.float32)
        hydrogen_b_factors = np.empty((0, NUM_HYDROGEN_SLOTS), dtype=np.float32)
        heavy_occupancies = np.empty((0, NUM_HEAVY_SLOTS), dtype=np.float32)
        is_chain_break_after = np.empty(0, dtype=bool)
    else:
        orig_chain_ids = np.array([r.initial_chain_id for r in residues], dtype=np.uint32)
        chain_ids = np.empty(num_residues, dtype=np.uint32)
        residue_types = np.array([r.res_type for r in residues], dtype=np.uint8)
        heavy_coordinates = np.stack([r.heavy_coords for r in residues], axis=0).astype(
            np.float32, copy=False
        )
        hydrogen_coordinates = np.stack([r.hydrogen_coords for r in residues], axis=0).astype(
            np.float32, copy=False
        )
        heavy_b_factors = np.stack([r.heavy_b_factors for r in residues], axis=0).astype(
            np.float32, copy=False
        )
        hydrogen_b_factors = np.stack([r.hydrogen_b_factors for r in residues], axis=0).astype(
            np.float32, copy=False
        )
        heavy_occupancies = np.stack([r.heavy_occupancies for r in residues], axis=0).astype(
            np.float32, copy=False
        )
        chain_names = np.empty(num_residues, dtype=object)
        chain_names[:] = [r.raw_chain for r in residues]
        residue_numbers = np.array([r.res_num for r in residues], dtype=np.int32)
        insertion_codes = np.empty(num_residues, dtype=object)
        insertion_codes[:] = [r.ins_code for r in residues]
        ter_after_residue = np.array([r.ter_after for r in residues], dtype=bool)
        protonation_states = np.empty(num_residues, dtype=object)
        protonation_states[:] = [r.protonation for r in residues]
        is_chain_break_after = np.zeros(num_residues, dtype=bool)

        chain_offset = 0
        chain_ids[0] = orig_chain_ids[0]
        check_breaks = chain_break_cutoff > 0.0
        break_count = 0
        if num_residues > 1:
            ca_all = heavy_coordinates[:, _CA_SLOT, :]
            diffs = ca_all[1:] - ca_all[:-1]
            dists = np.linalg.norm(diffs, axis=-1)
            finite_pair: NDArray[np.bool_] = np.asarray(
                np.isfinite(ca_all[1:]).all(axis=-1) & np.isfinite(ca_all[:-1]).all(axis=-1),
                dtype=bool,
            )
            for i in range(1, num_residues):
                same_orig_chain = orig_chain_ids[i] == orig_chain_ids[i - 1]
                if not same_orig_chain:
                    ter_after_residue[i - 1] = True
                elif check_breaks and finite_pair[i - 1] and float(dists[i - 1]) > chain_break_cutoff:
                    chain_offset += 1
                    ter_after_residue[i - 1] = True
                    is_chain_break_after[i - 1] = True
                    break_count += 1
                chain_ids[i] = orig_chain_ids[i] + chain_offset
        ter_after_residue[-1] = True

        if break_count > 0:
            log.warning(
                f"Detected {break_count} CA-CA chain break(s) > {chain_break_cutoff:.2f} Å; "
                "split into separate chain segments (adjust with --chain-break-cutoff)."
            )

        loc_types = determine_loc_types(chain_ids)
        heavy_mask = determine_heavy_mask(residue_types, loc_types, heavy_coordinates)
        hydrogen_mask = np.zeros(num_residues, dtype=bool)

    hetatm_coords_list = [
        [rec.x, rec.y, rec.z]
        for rec in hetatm_records
        if not _is_hydrogen_hetatm(rec.atom_name, rec.element)
        and np.isfinite(rec.x)
        and np.isfinite(rec.y)
        and np.isfinite(rec.z)
    ]
    hetatm_records_out = hetatm_records if hetatm_records else None
    hetatm_coords_out = (
        np.asarray(hetatm_coords_list, dtype=np.float32) if hetatm_coords_list else None
    )

    max_abs = 0.0
    if num_residues > 0:
        for arr in (heavy_coordinates, hydrogen_coordinates):
            fin = np.isfinite(arr)
            if np.any(fin):
                max_abs = max(max_abs, float(np.max(np.abs(arr[fin]))))
    if hetatm_coords_out is not None and len(hetatm_coords_out) > 0:
        max_abs = max(max_abs, float(np.max(np.abs(hetatm_coords_out))))
    if max_abs >= 1e5:
        log.warning(
            f"Large coordinate magnitude ({max_abs:.1f} Å >= 1e5 Å) may experience float32 precision loss."
        )

    system = System(
        chain_ids=chain_ids,
        residue_types=residue_types,
        loc_types=loc_types,
        heavy_coordinates=heavy_coordinates,
        hydrogen_coordinates=hydrogen_coordinates,
        heavy_mask=heavy_mask,
        hydrogen_mask=hydrogen_mask,
        chain_names=chain_names,
        residue_numbers=residue_numbers,
        insertion_codes=insertion_codes,
        ter_after_residue=ter_after_residue,
        cryst1=cryst1,
        box_vectors=box_vectors,
        hetatm_records=hetatm_records_out,
        hetatm_coordinates=hetatm_coords_out,
        protonation_states=protonation_states,
        heavy_b_factors=heavy_b_factors,
        hydrogen_b_factors=hydrogen_b_factors,
        heavy_occupancies=heavy_occupancies,
        is_chain_break_after=is_chain_break_after,
    )
    if num_residues > 0:
        caps = detect_terminal_caps(system)
        system.hydrogen_mask = determine_hydrogen_mask(
            residue_types,
            loc_types,
            hydrogen_coordinates,
            heavy_coordinates=heavy_coordinates,
            protonation_states=protonation_states,
            terminal_caps=caps,
        )
    return system


def _new_parsed_residue(
    raw_chain: str,
    label_chain: str,
    res_num: int,
    ins_code: str,
    res_type: int,
    res_name: str,
    protonation: str,
    chain_counter: int,
    alt_rank: tuple[int, str],
) -> _ParsedResidue:
    return _ParsedResidue(
        raw_chain=raw_chain,
        label_chain=label_chain,
        res_num=res_num,
        ins_code=ins_code,
        res_type=res_type,
        res_name=res_name,
        protonation=protonation,
        initial_chain_id=chain_counter,
        heavy_coords=np.full((NUM_HEAVY_SLOTS, 3), np.nan, dtype=np.float32),
        hydrogen_coords=np.full((NUM_HYDROGEN_SLOTS, 3), np.nan, dtype=np.float32),
        heavy_b_factors=np.full((NUM_HEAVY_SLOTS,), np.nan, dtype=np.float32),
        hydrogen_b_factors=np.full((NUM_HYDROGEN_SLOTS,), np.nan, dtype=np.float32),
        heavy_occupancies=np.full((NUM_HEAVY_SLOTS,), np.nan, dtype=np.float32),
        heavy_alt_rank={},
        h_alt_rank={},
        res_alt_rank=alt_rank,
    )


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

    models_data: list[tuple[list[_ParsedResidue], list[HetatmRecord], str | None]] = []
    residues: list[_ParsedResidue] = []
    hetatm_records: list[HetatmRecord] = []
    hetatm_by_key: dict[tuple[int, str, str, str, str, int, str, str], tuple[tuple[int, str], int]] = {}
    passthrough_atom_resnames: set[str] = set()

    seen_model = False
    in_model = True
    in_explicit_model = False
    total_models = 0

    force_new_chain = False
    current_chain_key: str | None = None
    current_res_key: tuple[str, int, str] | None = None
    chain_counter: int = -1
    hetatm_chain_group: int = 0
    last_record_kind: str | None = None
    pending_ter_for_passthrough = False
    last_passthrough_atom_idx: int | None = None

    def _flush_model(*, force: bool = False) -> None:
        nonlocal residues, hetatm_records, hetatm_by_key, model_cryst1
        nonlocal force_new_chain, current_chain_key, current_res_key, chain_counter
        nonlocal hetatm_chain_group, last_record_kind, pending_ter_for_passthrough, last_passthrough_atom_idx
        eff_cryst1 = model_cryst1 if model_cryst1 is not None else global_cryst1
        if force or residues or hetatm_records:
            models_data.append((residues, hetatm_records, eff_cryst1))
        residues = []
        hetatm_records = []
        hetatm_by_key = {}
        model_cryst1 = None
        force_new_chain = False
        current_chain_key = None
        current_res_key = None
        chain_counter = -1
        hetatm_chain_group = 0
        last_record_kind = None
        pending_ter_for_passthrough = False
        last_passthrough_atom_idx = None

    try:
        with _open_read(path) as f:
            for line_num, line in enumerate(f, start=1):
                if line.startswith("MODEL"):
                    if not seen_model:
                        if residues or hetatm_records:
                            # Pre-MODEL coordinates belong to a distinct initial model
                            total_models += 1
                            _flush_model(force=True)
                            seen_model = True
                            total_models += 1
                            if all_models:
                                in_model = True
                                in_explicit_model = True
                            else:
                                in_model = False
                                in_explicit_model = False
                        else:
                            total_models += 1
                            seen_model = True
                            in_model = True
                            in_explicit_model = True
                    else:
                        total_models += 1
                        if all_models:
                            if in_explicit_model or residues or hetatm_records:
                                _flush_model(force=in_explicit_model)
                            in_model = True
                            in_explicit_model = True
                        else:
                            in_model = False
                            in_explicit_model = False
                    continue
                if line.startswith("ENDMDL"):
                    if seen_model and in_model:
                        if all_models:
                            _flush_model(force=in_explicit_model)
                        in_model = False
                        in_explicit_model = False
                    elif not seen_model and (residues or hetatm_records):
                        total_models += 1
                        _flush_model(force=True)
                        seen_model = True
                        in_model = False
                        in_explicit_model = False
                    continue
                if line[:6].strip() == "END":
                    break

                if seen_model and not in_model:
                    continue

                if line.startswith("CRYST1"):
                    cryst_line = line.rstrip("\r\n")
                    if not seen_model:
                        if global_cryst1 is None:
                            global_cryst1 = cryst_line
                    elif model_cryst1 is None:
                        model_cryst1 = cryst_line
                    continue

                if line.startswith("TER"):
                    if last_record_kind == "PASSTHROUGH_ATOM" and last_passthrough_atom_idx is not None:
                        hetatm_records[last_passthrough_atom_idx].ter_after = True
                    elif residues:
                        residues[-1].ter_after = True
                    force_new_chain = True
                    current_res_key = None
                    pending_ter_for_passthrough = True
                    last_record_kind = None
                    hetatm_chain_group += 1
                    continue

                is_atom = line.startswith("ATOM  ")
                is_hetatm = line.startswith("HETATM")
                if not (is_atom or is_hetatm):
                    continue

                padded = line.rstrip("\r\n").ljust(80)
                atom_name = padded[12:16].strip()
                alt_loc = padded[16]
                raw_res_name = padded[17:20].strip()
                raw_chain = padded[21]
                res_num_str = padded[22:26].strip()
                ins_code = padded[26]
                try:
                    x = float(padded[30:38])
                    y = float(padded[38:46])
                    z = float(padded[46:54])
                except ValueError as exc:
                    raise InputFileError(
                        f"Malformed coordinates in '{path}' at line {line_num}."
                    ) from exc
                if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                    raise InputFileError(
                        f"Non-finite coordinates in '{path}' at line {line_num}."
                    )

                occ_str = padded[54:60].strip()
                bfac_str = padded[60:66].strip()
                try:
                    occupancy = float(occ_str) if occ_str else 1.0
                except ValueError:
                    occupancy = 1.0
                try:
                    b_factor = float(bfac_str) if bfac_str else 0.0
                except ValueError:
                    b_factor = 0.0
                if not (math.isfinite(occupancy) and math.isfinite(b_factor)):
                    raise InputFileError(
                        f"Non-finite occupancy or B-factor in '{path}' at line {line_num}."
                    )
                element = padded[76:78].strip()
                charge = padded[78:80].strip()

                # Polymer selenomethionine: treat HETATM MSE as polymer if it has backbone atom or continues a chain
                is_poly_mse = (
                    is_hetatm
                    and raw_res_name == "MSE"
                    and (
                        atom_name in ("N", "CA", "C", "O")
                        or (
                            not force_new_chain
                            and current_chain_key == raw_chain
                            and last_record_kind == "POLY"
                        )
                    )
                )
                res_name = ALTERNATIVE_RESIDUE_NAME.get(raw_res_name, raw_res_name)
                res_type = RESIDUE_TYPE_ENCODER.get(res_name)

                if (is_atom or is_poly_mse) and res_type is not None:
                    pending_ter_for_passthrough = False
                    last_record_kind = "POLY"
                    try:
                        res_num = _parse_pdb_int(res_num_str)
                    except ValueError as exc:
                        raise InputFileError(
                            f"Invalid residue number {res_num_str!r} in '{path}' at line {line_num}."
                        ) from exc

                    protonation = PROTONATION_ALIAS_MAP.get(raw_res_name, "")
                    new_chain = (
                        force_new_chain
                        or current_chain_key is None
                        or raw_chain != current_chain_key
                    )
                    res_key = (raw_chain, res_num, ins_code)
                    new_residue = new_chain or (res_key != current_res_key)

                    if new_chain:
                        if current_chain_key is not None and not force_new_chain:
                            hetatm_chain_group += 1
                        if residues and not residues[-1].ter_after:
                            residues[-1].ter_after = True
                        chain_counter += 1
                        current_chain_key = raw_chain
                        force_new_chain = False

                    alt_rank = _altloc_rank(alt_loc)
                    if new_residue:
                        current_res_key = res_key
                        res_idx = len(residues)
                        if res_name != raw_res_name:
                            log.warning(f"Renaming {raw_res_name}:{res_idx} to {res_name}:{res_idx}")
                        residues.append(
                            _new_parsed_residue(
                                raw_chain=raw_chain,
                                label_chain=raw_chain,
                                res_num=res_num,
                                ins_code=ins_code,
                                res_type=res_type,
                                res_name=res_name,
                                protonation=protonation,
                                chain_counter=chain_counter,
                                alt_rank=alt_rank,
                            )
                        )
                    else:
                        # Microheterogeneity: prefer lower altloc rank if residue name differs
                        curr_res = residues[-1]
                        if res_type != curr_res.res_type:
                            if alt_rank < curr_res.res_alt_rank:
                                residues[-1] = _new_parsed_residue(
                                    raw_chain=raw_chain,
                                    label_chain=raw_chain,
                                    res_num=res_num,
                                    ins_code=ins_code,
                                    res_type=res_type,
                                    res_name=res_name,
                                    protonation=protonation,
                                    chain_counter=chain_counter,
                                    alt_rank=alt_rank,
                                )
                            else:
                                continue
                        elif alt_rank < curr_res.res_alt_rank:
                            curr_res.res_alt_rank = alt_rank

                    res_idx = len(residues) - 1
                    _insert_atom(
                        residues[res_idx],
                        atom_name,
                        alt_loc,
                        x,
                        y,
                        z,
                        occupancy,
                        b_factor,
                        element,
                        res_idx,
                        log,
                    )
                else:
                    if is_atom:
                        passthrough_atom_resnames.add(raw_res_name)
                        rec_before_idx: int | None = len(residues)
                        rec_ter_before = pending_ter_for_passthrough or (
                            last_record_kind == "POLY"
                            and bool(residues)
                            and raw_chain != residues[-1].raw_chain
                        )
                        if (
                            last_record_kind == "PASSTHROUGH_ATOM"
                            and last_passthrough_atom_idx is not None
                            and raw_chain != hetatm_records[last_passthrough_atom_idx].chain_name
                        ):
                            hetatm_records[last_passthrough_atom_idx].ter_after = True
                            rec_ter_before = True
                            hetatm_chain_group += 1
                        elif (
                            last_record_kind == "POLY"
                            and bool(residues)
                            and raw_chain != residues[-1].raw_chain
                        ):
                            hetatm_chain_group += 1
                        pending_ter_for_passthrough = False
                    else:
                        rec_before_idx = None
                        rec_ter_before = False
                    try:
                        res_num = _parse_pdb_int(res_num_str, default=0)
                    except ValueError:
                        res_num = 0
                    saved_idx = _record_hetatm(
                        hetatm_records,
                        hetatm_by_key,
                        HetatmRecord(
                            atom_name=atom_name,
                            alt_loc=alt_loc,
                            res_name=raw_res_name,
                            chain_name=raw_chain,
                            res_num=res_num,
                            ins_code=ins_code,
                            x=x,
                            y=y,
                            z=z,
                            occupancy=occupancy,
                            b_factor=b_factor,
                            element=element,
                            charge=charge,
                            record_type="ATOM" if is_atom else "HETATM",
                            before_residue_idx=rec_before_idx,
                            ter_before=rec_ter_before,
                            ter_after=False,
                        ),
                        chain_group_id=hetatm_chain_group,
                    )
                    if is_atom:
                        last_record_kind = "PASSTHROUGH_ATOM"
                        last_passthrough_atom_idx = saved_idx
    except FileNotFoundError:
        raise
    except (OSError, EOFError, zlib.error, UnicodeDecodeError) as exc:
        raise InputFileError(f"Failed to read '{path}': {exc}") from exc

    if residues or hetatm_records or (all_models and in_explicit_model):
        _flush_model(force=all_models and in_explicit_model)

    if passthrough_atom_resnames:
        names_str = ", ".join(sorted(passthrough_atom_resnames))
        log.info(f"Preserving non-protein ATOM residue(s) as rigid obstacles: {names_str}")

    if not all_models and total_models > 1:
        log.warning(
            f"Input PDB contains {total_models} models; only the first MODEL was parsed "
            "(use --all-models to process every model)."
        )

    if not models_data:
        return [
            _assemble_system(
                [], global_cryst1, None, [], chain_break_cutoff=chain_break_cutoff, log=log
            )
        ]

    return [
        _assemble_system(
            res_list,
            frame_cryst1,
            None,
            het_list,
            chain_break_cutoff=chain_break_cutoff,
            log=log,
        )
        for res_list, het_list, frame_cryst1 in models_data
    ]


def system_from_pdb_path(
    pdb_path: Path | str,
    logger: Logger | None = None,
    *,
    chain_break_cutoff: float = _DEFAULT_CA_CHAIN_BREAK_THRESHOLD,
) -> System:
    return systems_from_pdb_path(
        pdb_path,
        logger=logger,
        all_models=False,
        chain_break_cutoff=chain_break_cutoff,
    )[0]


def _tokenize_cif_row(line: str) -> list[str]:
    if "'" not in line and '"' not in line and "#" not in line:
        return line.split()
    tokens: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n:
            break
        ch = line[i]
        if ch == "#":
            break
        if ch in ("'", '"'):
            quote = ch
            i += 1
            start = i
            while i < n:
                if line[i] == quote and (i + 1 == n or line[i + 1].isspace()):
                    break
                i += 1
            tokens.append(line[start:i])
            if i < n and line[i] == quote:
                i += 1
        else:
            start = i
            while i < n and not line[i].isspace():
                i += 1
            tokens.append(line[start:i])
    return tokens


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
        if (
            not stripped.startswith(";")
            and "'" not in stripped
            and '"' not in stripped
            and "#" not in stripped
        ):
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
    model_residues: dict[tuple[int, str], list[_ParsedResidue]] = {}
    model_hetatms: dict[tuple[int, str], list[HetatmRecord]] = {}
    model_het_keys: dict[
        tuple[int, str],
        dict[tuple[int, str, str, str, str, int, str, str], tuple[tuple[int, str], int]],
    ] = {}
    model_state: dict[tuple[int, str], list] = {}
    passthrough_atom_resnames: set[str] = set()

    first_model: tuple[int, str] | None = None
    extra_models_seen: set[tuple[int, str]] = set()

    def _get_model_buckets(model_key: tuple[int, str]):
        if model_key not in model_residues:
            model_order.append(model_key)
            model_residues[model_key] = []
            model_hetatms[model_key] = []
            model_het_keys[model_key] = {}
            # [current_chain_key, current_res_key, chain_counter, last_kind, last_pt_chain, last_pt_idx, het_chain_group]
            model_state[model_key] = [None, None, -1, None, None, None, 0]
        return (
            model_residues[model_key],
            model_hetatms[model_key],
            model_het_keys[model_key],
            model_state[model_key],
        )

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

        residues, hetatm_records, hetatm_by_key, state = _get_model_buckets(model_key)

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

        x_str = _get("_atom_site.cartn_x", "")
        y_str = _get("_atom_site.cartn_y", "")
        z_str = _get("_atom_site.cartn_z", "")
        if not x_str or not y_str or not z_str:
            raise InputFileError(f"Missing coordinates in '{path}'.")
        try:
            x = _parse_cif_float(x_str)
            y = _parse_cif_float(y_str)
            z = _parse_cif_float(z_str)
        except ValueError as exc:
            raise InputFileError(f"Malformed coordinates in '{path}'.") from exc
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise InputFileError(f"Non-finite coordinates in '{path}'.")

        occ_str = _get("_atom_site.occupancy", "")
        try:
            occupancy = _parse_cif_float(occ_str) if occ_str else 1.0
        except ValueError:
            occupancy = 1.0
        bfac_str = _get("_atom_site.b_iso_or_equiv", "")
        try:
            b_factor = _parse_cif_float(bfac_str) if bfac_str else 0.0
        except ValueError:
            b_factor = 0.0
        if not (math.isfinite(occupancy) and math.isfinite(b_factor)):
            raise InputFileError(f"Non-finite occupancy or B-factor in '{path}'.")

        element = _get("_atom_site.type_symbol", "")
        charge = _get("_atom_site.pdbx_formal_charge", "")

        is_poly_mse = (
            group_pdb == "HETATM"
            and raw_res_name == "MSE"
            and (label_seq_raw != "" or "_atom_site.label_seq_id" not in col_idx)
        )
        res_name = ALTERNATIVE_RESIDUE_NAME.get(raw_res_name, raw_res_name)
        res_type = RESIDUE_TYPE_ENCODER.get(res_name)

        if (group_pdb == "ATOM" or is_poly_mse) and res_type is not None:
            try:
                res_num = int(seq_str)
            except ValueError as exc:
                raise InputFileError(
                    f"Invalid sequence id {seq_str!r} in '{path}'."
                ) from exc

            protonation = PROTONATION_ALIAS_MAP.get(raw_res_name, "")
            (
                current_chain_key,
                current_res_key,
                chain_counter,
                last_kind,
                last_pt_chain,
                last_pt_idx,
                het_chain_group,
            ) = state
            if (
                last_kind == "PASSTHROUGH_ATOM"
                and last_pt_idx is not None
                and chain_split_key != last_pt_chain
            ):
                hetatm_records[last_pt_idx].ter_after = True
                het_chain_group += 1
            new_chain = current_chain_key is None or chain_split_key != current_chain_key
            res_key = (chain_split_key, res_num, ins_code)
            new_residue = new_chain or (res_key != current_res_key)

            if new_chain:
                if current_chain_key is not None and last_kind != "PASSTHROUGH_ATOM":
                    het_chain_group += 1
                if residues and not residues[-1].ter_after:
                    residues[-1].ter_after = True
                chain_counter += 1
                current_chain_key = chain_split_key

            alt_rank = _altloc_rank(alt_loc)
            if new_residue:
                current_res_key = res_key
                res_idx = len(residues)
                if res_name != raw_res_name:
                    log.warning(f"Renaming {raw_res_name}:{res_idx} to {res_name}:{res_idx}")
                residues.append(
                    _new_parsed_residue(
                        raw_chain=raw_chain,
                        label_chain=label_chain or raw_chain,
                        res_num=res_num,
                        ins_code=ins_code,
                        res_type=res_type,
                        res_name=res_name,
                        protonation=protonation,
                        chain_counter=chain_counter,
                        alt_rank=alt_rank,
                    )
                )
            else:
                curr_res = residues[-1]
                if res_type != curr_res.res_type:
                    if alt_rank < curr_res.res_alt_rank:
                        residues[-1] = _new_parsed_residue(
                            raw_chain=raw_chain,
                            label_chain=label_chain or raw_chain,
                            res_num=res_num,
                            ins_code=ins_code,
                            res_type=res_type,
                            res_name=res_name,
                            protonation=protonation,
                            chain_counter=chain_counter,
                            alt_rank=alt_rank,
                        )
                    else:
                        state[0] = current_chain_key
                        state[1] = current_res_key
                        state[2] = chain_counter
                        state[3] = "POLY"
                        state[6] = het_chain_group
                        return
                elif alt_rank < curr_res.res_alt_rank:
                    curr_res.res_alt_rank = alt_rank

            state[0] = current_chain_key
            state[1] = current_res_key
            state[2] = chain_counter
            state[3] = "POLY"
            state[6] = het_chain_group

            res_idx = len(residues) - 1
            _insert_atom(
                residues[res_idx],
                atom_name,
                alt_loc,
                x,
                y,
                z,
                occupancy,
                b_factor,
                element,
                res_idx,
                log,
            )
        else:
            if group_pdb == "ATOM":
                passthrough_atom_resnames.add(raw_res_name)
                rec_before_idx = len(residues)
                rec_ter_before = False
                last_kind = state[3]
                last_pt_chain = state[4]
                last_pt_idx = state[5]
                if last_kind == "PASSTHROUGH_ATOM" and last_pt_idx is not None:
                    if chain_split_key != last_pt_chain:
                        hetatm_records[last_pt_idx].ter_after = True
                        rec_ter_before = True
                        state[6] += 1
                elif last_kind == "POLY" and residues:
                    prev_res = residues[-1]
                    if chain_split_key != (prev_res.label_chain, prev_res.raw_chain):
                        rec_ter_before = True
                        prev_res.ter_after = True
                        state[6] += 1
            else:
                rec_before_idx = None
                rec_ter_before = False
            try:
                res_num = int(seq_str) if seq_str else 0
            except ValueError:
                res_num = 0
            saved_idx = _record_hetatm(
                hetatm_records,
                hetatm_by_key,
                HetatmRecord(
                    atom_name=atom_name,
                    alt_loc=alt_loc,
                    res_name=raw_res_name,
                    chain_name=raw_chain,
                    res_num=res_num,
                    ins_code=ins_code,
                    x=x,
                    y=y,
                    z=z,
                    occupancy=occupancy,
                    b_factor=b_factor,
                    element=element,
                    charge=charge,
                    record_type=group_pdb,
                    before_residue_idx=rec_before_idx,
                    ter_before=rec_ter_before,
                    ter_after=False,
                ),
                chain_group_id=state[6],
                sub_group=label_chain,
            )
            if group_pdb == "ATOM":
                state[3] = "PASSTHROUGH_ATOM"
                state[4] = chain_split_key
                state[5] = saved_idx

    _CELL_TAGS = frozenset({
        "_cell.length_a",
        "_cell.length_b",
        "_cell.length_c",
        "_cell.angle_alpha",
        "_cell.angle_beta",
        "_cell.angle_gamma",
        "_cell.z_pdb",
        "_symmetry.space_group_name_h-m",
    })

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

    try:
        with _open_read(path) as f:
            tok_iter = _iter_cif_tokens(f)
            pending: tuple[str, bool] | None = None

            def _next_tok() -> tuple[str, bool] | None:
                nonlocal pending
                if pending is not None:
                    t = pending
                    pending = None
                    return t
                return next(tok_iter, None)

            while True:
                item = _next_tok()
                if item is None:
                    break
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
                    while True:
                        nxt = _next_tok()
                        if nxt is None:
                            break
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
                    while True:
                        nxt = _next_tok()
                        if nxt is None:
                            break
                        ntok, nq = nxt
                        ntok_low = ntok.lower()
                        if not nq and (
                            ntok_low in ("loop_", "stop_", "global_")
                            or ntok_low.startswith("data_")
                            or ntok_low.startswith("save_")
                            or ntok_low.startswith("_")
                        ):
                            pending = nxt
                            break
                        if is_atom_loop:
                            row_buf.append(ntok)
                            row_q_buf.append(nq)
                            if len(row_buf) == n_cols:
                                _process_atom_row(row_buf, row_q_buf, col_idx, block_idx)
                                row_buf = []
                                row_q_buf = []
                        elif is_cell_loop:
                            row_buf.append(ntok)
                            row_q_buf.append(nq)
                            if len(row_buf) == n_cols:
                                for col_tag, col_val, col_q in zip(
                                    headers, row_buf, row_q_buf, strict=True
                                ):
                                    if col_tag in _CELL_TAGS and (
                                        col_q or col_val not in (".", "?")
                                    ):
                                        _apply_cell_tag(block_idx, col_tag, col_val)
                                row_buf = []
                                row_q_buf = []
                    if is_atom_loop and row_buf:
                        raise InputFileError(
                            f"Truncated _atom_site loop row in '{path}' "
                            f"(expected {n_cols} columns, got {len(row_buf)})."
                        )
                elif not quoted and tok_low in _CELL_TAGS:
                    val_item = _next_tok()
                    if val_item is not None:
                        val_tok, val_q = val_item
                        if val_q or val_tok not in (".", "?"):
                            _apply_cell_tag(block_idx, tok_low, val_tok)
    except FileNotFoundError:
        raise
    except (OSError, EOFError, zlib.error, UnicodeDecodeError) as exc:
        raise InputFileError(f"Failed to read '{path}': {exc}") from exc

    # Build box_vectors and CRYST1 string per data_ block
    block_cryst: dict[int, tuple[str | None, NDArray[np.float64] | None]] = {}
    for b_idx, cvals in block_cell_vals.items():
        c1: str | None = None
        bv: NDArray[np.float64] | None = None
        if {"_cell.length_a", "_cell.length_b", "_cell.length_c"} <= cvals.keys():
            try:
                a = _parse_cif_float(cvals["_cell.length_a"])
                b = _parse_cif_float(cvals["_cell.length_b"])
                c = _parse_cif_float(cvals["_cell.length_c"])
                alpha = _parse_cif_float(cvals.get("_cell.angle_alpha", "90.0"))
                beta = _parse_cif_float(cvals.get("_cell.angle_beta", "90.0"))
                gamma = _parse_cif_float(cvals.get("_cell.angle_gamma", "90.0"))
                bv = cell_params_to_box_vectors(a, b, c, alpha, beta, gamma)
                if bv is not None:
                    c1 = format_cryst1_from_cell(
                        a,
                        b,
                        c,
                        alpha,
                        beta,
                        gamma,
                        space_group=block_space_group.get(b_idx, "P 1"),
                        z_value=block_z_value.get(b_idx, 1),
                    )
            except ValueError:
                pass
        block_cryst[b_idx] = (c1, bv)

    if passthrough_atom_resnames:
        names_str = ", ".join(sorted(passthrough_atom_resnames))
        log.info(f"Preserving non-protein ATOM residue(s) as rigid obstacles: {names_str}")

    if not all_models and extra_models_seen and first_model is not None:
        log.warning(
            f"Input mmCIF contains {1 + len(extra_models_seen)} models; "
            f"only the first model ({first_model[1]}) was parsed "
            "(use --all-models to process every model)."
        )

    for m_key in model_order:
        st = model_state[m_key]
        if st[3] == "PASSTHROUGH_ATOM" and st[5] is not None:
            model_hetatms[m_key][st[5]].ter_after = True

    if not model_order:
        c0, bv0 = block_cryst.get(0, (None, None))
        return [
            _assemble_system(
                [], c0, bv0, [], chain_break_cutoff=chain_break_cutoff, log=log
            )
        ]

    out_systems: list[System] = []
    for m_key in model_order:
        b_idx = m_key[0]
        c_b, bv_b = block_cryst.get(b_idx, (None, None))
        out_systems.append(
            _assemble_system(
                model_residues[m_key],
                c_b,
                bv_b.copy() if bv_b is not None else None,
                model_hetatms[m_key],
                chain_break_cutoff=chain_break_cutoff,
                log=log,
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
        cif_path,
        logger=logger,
        all_models=False,
        chain_break_cutoff=chain_break_cutoff,
    )[0]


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
        offset = res_num - 10000
        upper_span = 26 * (36**3)
        if offset < upper_span:
            val = offset + 10 * (36**3)
            chars = []
            for _ in range(4):
                val, rem = divmod(val, 36)
                chars.append(_BASE36_UPPER[rem])
            return "".join(reversed(chars))
        lower_offset = offset - upper_span
        if lower_offset < upper_span:
            val = lower_offset + 10 * (36**3)
            chars = []
            for _ in range(4):
                val, rem = divmod(val, 36)
                chars.append(_BASE36_LOWER[rem])
            return "".join(reversed(chars))
        return f"{((res_num - 1) % 9999) + 1:>4}"
    return f"{-(((-res_num - 1) % 999) + 1):>4}"


def _format_pdb_serial(atom_id: int) -> str:
    """Format a 5-column PDB atom serial (1-indexed) using Hybrid-36 beyond 99999."""
    serial = atom_id + 1
    if 1 <= serial <= 99999:
        return f"{serial:>5}"
    if serial >= 100000:
        offset = serial - 100000
        upper_span = 26 * (36**4)
        if offset < upper_span:
            val = offset + 10 * (36**4)
            chars = []
            for _ in range(5):
                val, rem = divmod(val, 36)
                chars.append(_BASE36_UPPER[rem])
            return "".join(reversed(chars))
        lower_offset = offset - upper_span
        if lower_offset < upper_span:
            val = lower_offset + 10 * (36**4)
            chars = []
            for _ in range(5):
                val, rem = divmod(val, 36)
                chars.append(_BASE36_LOWER[rem])
            return "".join(reversed(chars))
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
    if -999.999 <= val <= 9999.999:
        s = f"{val:>8.3f}"
        if len(s) == 8:
            return s
    if -9999.99 <= val <= 99999.99:
        s = f"{val:>8.2f}"
        if len(s) == 8:
            return s
    if -99999.9 <= val <= 999999.9:
        s = f"{val:>8.1f}"
        if len(s) == 8:
            return s
    s = f"{val:>8.0f}"
    if len(s) != 8:
        raise OutputFormatError(
            f"Coordinate value {val!r} overflows 8-character PDB fixed-width format."
        )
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


def _write_pdb_body(
    pdb: TextIO,
    system: System,
    *,
    write_cryst1: bool = True,
    write_end: bool = True,
) -> None:
    buf: list[str] = []

    def _emit(line: str) -> None:
        buf.append(line)
        if len(buf) >= 4096:
            pdb.write("".join(buf))
            buf.clear()

    chain_names_gen = chain_id_generator()
    if write_cryst1:
        cryst1_line = system.cryst1
        if cryst1_line is None and system.box_vectors is not None:
            params = box_vectors_to_cell_params(system.box_vectors)
            if params is not None:
                cryst1_line = format_cryst1_from_cell(*params)
        if cryst1_line is not None:
            _emit(f"{cryst1_line.rstrip()}\n")

    atom_id = 0
    residue_id = 0
    current_chain_id = None
    fallback_chain = next(chain_names_gen)
    just_wrote_ter = False
    warned_long_resnames: set[str] = set()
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

    for idx in range(n_res):
        chain_id = int(system.chain_ids[idx])
        chain_changed = False
        if current_chain_id is None:
            current_chain_id = chain_id
        elif current_chain_id != chain_id:
            chain_changed = True
            current_chain_id = chain_id
            residue_id = 0
            fallback_chain = next(chain_names_gen)

        bucket = atom_passthrough_buckets.get(idx)
        if bucket:
            _emit_atom_bucket(bucket, chain_changed=chain_changed)
        elif chain_changed and not just_wrote_ter and atom_id > 0:
            _emit("TER\n")
            just_wrote_ter = True

        residue_type = int(system.residue_types[idx])
        prot = (
            str(system.protonation_states[idx] or "").strip().upper()
            if system.protonation_states is not None
            else ""
        )
        residue_name = prot if prot in PROTONATION_OUTPUT_NAMES else RESIDUE_TYPE_DECODER[residue_type]

        if system.chain_names is not None:
            raw_chain = str(system.chain_names[idx])
            chain_char = raw_chain[0] if raw_chain else " "
        else:
            chain_char = fallback_chain[0]

        if system.residue_numbers is not None:
            res_num_fmt = _format_pdb_resnum(int(system.residue_numbers[idx]))
        else:
            res_num_fmt = _format_pdb_resnum(residue_id + 1)

        if system.insertion_codes is not None and system.insertion_codes[idx]:
            ins_char = str(system.insertion_codes[idx])[0]
        else:
            ins_char = " "

        # Residue fallback B-factor (from CA, e.g. AlphaFold pLDDT)
        ca_bfac = 0.0
        if system.heavy_b_factors is not None and np.isfinite(system.heavy_b_factors[idx, _CA_SLOT]):
            ca_bfac = float(system.heavy_b_factors[idx, _CA_SLOT])

        heavy_coords = system.heavy_coordinates[idx]
        heavy_names = HEAVY_ATOM_TYPE_DECODER[residue_type]
        for atom_type, atom_coordinates in enumerate(heavy_coords):
            if not np.isfinite(atom_coordinates).all():
                continue
            x, y, z = float(atom_coordinates[0]), float(atom_coordinates[1]), float(atom_coordinates[2])
            atom_name = heavy_names[atom_type]
            elem = atom_name[0]
            atom_field = _format_pdb_atom_name(atom_name, elem)
            occ = (
                float(system.heavy_occupancies[idx, atom_type])
                if system.heavy_occupancies is not None
                and np.isfinite(system.heavy_occupancies[idx, atom_type])
                else 1.0
            )
            bfac = (
                float(system.heavy_b_factors[idx, atom_type])
                if system.heavy_b_factors is not None
                and np.isfinite(system.heavy_b_factors[idx, atom_type])
                else ca_bfac
            )
            serial_fmt = _format_pdb_serial(atom_id)
            _emit(
                f"ATOM  {serial_fmt} {atom_field} {residue_name:<3} "
                f"{chain_char}{res_num_fmt:>4}{ins_char}   "
                f"{_format_pdb_coord(x)}{_format_pdb_coord(y)}{_format_pdb_coord(z)}"
                f"{_format_pdb_float6(occ, 1.0)}{_format_pdb_float6(bfac, 0.0)}          {elem:>2}  \n"
            )
            atom_id += 1
            just_wrote_ter = False

        hydrogen_coords = system.hydrogen_coordinates[idx]
        h_names = HYDROGEN_ATOM_TYPE_DECODER[residue_type]
        for atom_type, atom_coordinates in enumerate(hydrogen_coords):
            if not np.isfinite(atom_coordinates).all():
                continue
            x, y, z = float(atom_coordinates[0]), float(atom_coordinates[1]), float(atom_coordinates[2])
            atom_name = h_names[atom_type]
            atom_field = _format_pdb_atom_name(atom_name, "H")
            bfac = (
                float(system.hydrogen_b_factors[idx, atom_type])
                if system.hydrogen_b_factors is not None
                and np.isfinite(system.hydrogen_b_factors[idx, atom_type])
                else ca_bfac
            )
            serial_fmt = _format_pdb_serial(atom_id)
            _emit(
                f"ATOM  {serial_fmt} {atom_field} {residue_name:<3} "
                f"{chain_char}{res_num_fmt:>4}{ins_char}   "
                f"{_format_pdb_coord(x)}{_format_pdb_coord(y)}{_format_pdb_coord(z)}"
                f"  1.00{_format_pdb_float6(bfac, 0.0)}           H  \n"
            )
            atom_id += 1
            just_wrote_ter = False

        residue_id += 1

    trailing_atom_bucket = atom_passthrough_buckets.get(n_res)
    if trailing_atom_bucket:
        _emit_atom_bucket(trailing_atom_bucket, chain_changed=False)
    elif n_res > 0 and not just_wrote_ter:
        _emit("TER\n")
        just_wrote_ter = True

    for rec in trailing_hetatms:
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


def _write_cif_header(cif: TextIO, system: System) -> None:
    cif.write("data_cgback\n")
    # Emit _cell.* and _symmetry.* when unit cell metadata is available
    cell_tuple = None
    space_group = "P 1"
    z_value = 1
    if system.cryst1 is not None:
        parsed = parse_cryst1_params(system.cryst1)
        if parsed is not None and cell_params_to_box_vectors(*parsed[:6]) is not None:
            cell_tuple = parsed[:6]
            space_group = parsed[6]
            z_value = parsed[7]
    if cell_tuple is None and system.box_vectors is not None:
        cell_tuple = box_vectors_to_cell_params(system.box_vectors)

    if cell_tuple is not None:
        a, b, c, alpha, beta, gamma = cell_tuple
        cif.write(
            f"_cell.length_a           {a:.3f}\n"
            f"_cell.length_b           {b:.3f}\n"
            f"_cell.length_c           {c:.3f}\n"
            f"_cell.angle_alpha        {alpha:.2f}\n"
            f"_cell.angle_beta         {beta:.2f}\n"
            f"_cell.angle_gamma        {gamma:.2f}\n"
            f"_cell.Z_PDB              {z_value}\n"
            f"_symmetry.space_group_name_H-M {_format_cif_field(space_group)}\n"
            "#\n"
        )

    cif.write(
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_entity_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n"
        "_atom_site.B_iso_or_equiv\n"
        "_atom_site.Cartn_x_esd\n"
        "_atom_site.Cartn_y_esd\n"
        "_atom_site.Cartn_z_esd\n"
        "_atom_site.occupancy_esd\n"
        "_atom_site.B_iso_or_equiv_esd\n"
        "_atom_site.pdbx_formal_charge\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.auth_comp_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_atom_id\n"
        "_atom_site.pdbx_PDB_model_num\n"
    )


def _write_cif_model_rows(
    cif: TextIO,
    system: System,
    *,
    model_num: int,
    atom_id_start: int = 0,
) -> int:
    buf: list[str] = []

    def _emit(line: str) -> None:
        buf.append(line)
        if len(buf) >= 4096:
            cif.write("".join(buf))
            buf.clear()

    chain_names_gen = chain_id_generator()
    label_chain_gen = chain_id_generator()
    atom_id = atom_id_start
    residue_id = 0
    used_label_chains: set[str] = set()
    n_res = len(system)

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

    poly_label_chains: list[str] = []
    poly_raw_chains: list[str] = []
    poly_auth_chains_fmt: list[str] = []
    cur_cid: int | None = None
    cur_lbl = ""
    fb_chain = next(chain_names_gen)
    for idx in range(n_res):
        chain_id = int(system.chain_ids[idx])
        new_poly_chain = False
        if cur_cid is None:
            cur_cid = chain_id
            new_poly_chain = True
        elif cur_cid != chain_id:
            cur_cid = chain_id
            fb_chain = next(chain_names_gen)
            new_poly_chain = True
        if system.chain_names is not None:
            raw_chain_val = _norm_chain_val(str(system.chain_names[idx]))
            auth_chain_c = _format_cif_field(raw_chain_val)
            preferred_lbl = raw_chain_val.strip()
        else:
            raw_chain_val = fb_chain
            auth_chain_c = fb_chain
            preferred_lbl = fb_chain
        if new_poly_chain:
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

    prev_chain_id: int | None = None
    for idx in range(n_res):
        chain_id = int(system.chain_ids[idx])
        if prev_chain_id is None:
            prev_chain_id = chain_id
        elif prev_chain_id != chain_id:
            prev_chain_id = chain_id
            residue_id = 0

        bucket = atom_passthrough_buckets.get(idx)
        if bucket:
            _emit_cif_atom_bucket(bucket, idx)

        current_label_chain = poly_label_chains[idx]
        auth_chain_c = poly_auth_chains_fmt[idx]

        residue_type = int(system.residue_types[idx])
        prot = (
            str(system.protonation_states[idx] or "").strip().upper()
            if system.protonation_states is not None
            else ""
        )
        residue_name = prot if prot in PROTONATION_OUTPUT_NAMES else RESIDUE_TYPE_DECODER[residue_type]

        label_seq = residue_id + 1
        if system.residue_numbers is not None:
            auth_seq = int(system.residue_numbers[idx])
        else:
            auth_seq = label_seq

        if system.insertion_codes is not None and system.insertion_codes[idx]:
            ins_raw = str(system.insertion_codes[idx]).strip()
            ins_c = _format_cif_field(ins_raw)
        else:
            ins_c = "."

        ca_bfac = 0.0
        if system.heavy_b_factors is not None and np.isfinite(system.heavy_b_factors[idx, _CA_SLOT]):
            ca_bfac = float(system.heavy_b_factors[idx, _CA_SLOT])

        heavy_coords = system.heavy_coordinates[idx]
        heavy_names = HEAVY_ATOM_TYPE_DECODER[residue_type]
        for atom_type, atom_coordinates in enumerate(heavy_coords):
            if not np.isfinite(atom_coordinates).all():
                continue
            x, y, z = float(atom_coordinates[0]), float(atom_coordinates[1]), float(atom_coordinates[2])
            atom_name = heavy_names[atom_type]
            occ = (
                float(system.heavy_occupancies[idx, atom_type])
                if system.heavy_occupancies is not None
                and np.isfinite(system.heavy_occupancies[idx, atom_type])
                else 1.0
            )
            bfac = (
                float(system.heavy_b_factors[idx, atom_type])
                if system.heavy_b_factors is not None
                and np.isfinite(system.heavy_b_factors[idx, atom_type])
                else ca_bfac
            )
            _emit(
                f"ATOM  {(atom_id + 1):>5} {atom_name[0]:<3} {atom_name:<4} . "
                f"{residue_name:<4} {current_label_chain:<1} ? {label_seq:>5} {ins_c} "
                f"{x:10.4f} {y:10.4f} {z:10.4f} {occ:5.2f} {bfac:5.2f}  ?  ?  ?  ?  ?  .  "
                f"{auth_seq:>5} {residue_name:<4} {auth_chain_c:<1} {atom_name:>4} {model_num:>5}\n"
            )
            atom_id += 1

        hydrogen_coords = system.hydrogen_coordinates[idx]
        h_names = HYDROGEN_ATOM_TYPE_DECODER[residue_type]
        for atom_type, atom_coordinates in enumerate(hydrogen_coords):
            if not np.isfinite(atom_coordinates).all():
                continue
            x, y, z = float(atom_coordinates[0]), float(atom_coordinates[1]), float(atom_coordinates[2])
            atom_name = h_names[atom_type]
            bfac = (
                float(system.hydrogen_b_factors[idx, atom_type])
                if system.hydrogen_b_factors is not None
                and np.isfinite(system.hydrogen_b_factors[idx, atom_type])
                else ca_bfac
            )
            _emit(
                f"ATOM  {(atom_id + 1):>5} H   {atom_name:<4} . "
                f"{residue_name:<4} {current_label_chain:<1} ? {label_seq:>5} {ins_c} "
                f"{x:10.4f} {y:10.4f} {z:10.4f}  1.00 {bfac:5.2f}  ?  ?  ?  ?  ?  .  "
                f"{auth_seq:>5} {residue_name:<4} {auth_chain_c:<1} {atom_name:>4} {model_num:>5}\n"
            )
            atom_id += 1

        residue_id += 1

    trailing_atom_bucket = atom_passthrough_buckets.get(n_res)
    if trailing_atom_bucket:
        _emit_cif_atom_bucket(trailing_atom_bucket, n_res)

    het_label_chain_map: dict[tuple[str, str], str] = {}
    for rec in trailing_hetatms:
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
    path = Path(cif_path)
    with _open_write(path) as cif:
        _write_cif_header(cif, system)
        _write_cif_model_rows(cif, system, model_num=1, atom_id_start=0)


def write_cif_models(cif_path: Path | str, systems: Sequence[System]) -> None:
    """Write one or more System frames as a multi-model mmCIF (or .cif.gz) file."""
    path = Path(cif_path)
    if not systems:
        with _open_write(path) as cif:
            cif.write("data_cgback\n")
        return
    with _open_write(path) as cif:
        _write_cif_header(cif, systems[0])
        atom_id = 0
        for model_num, sys_frame in enumerate(systems, start=1):
            atom_id = _write_cif_model_rows(
                cif, sys_frame, model_num=model_num, atom_id_start=atom_id
            )
