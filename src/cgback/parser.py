import dataclasses
import itertools
import logging
import pathlib
import string
from logging import Logger
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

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
    RESIDUE_TYPE_123,
    RESIDUE_TYPE_321,
    RESIDUE_TYPE_DECODER,
    RESIDUE_TYPE_ENCODER,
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
    "cif_atom_record_is_ca",
    "count_ca_in_cif_atom_records",
    "count_ca_in_pdb_atom_records",
    "determine_heavy_mask",
    "determine_hydrogen_mask",
    "determine_loc_types",
    "make_intermediate_path",
    "pdb_atom_record_is_ca",
    "system_from_cif_path",
    "system_from_pdb_path",
    "write_cif_from_system",
    "write_pdb_from_system",
]

_LOGGER = logging.getLogger(__name__)
_CA_CHAIN_BREAK_THRESHOLD = 4.5
_CA_SLOT = BACKBONE_ATOM_TYPE_ENCODER["CA"]
_NON_HYDROGEN_H_ELEMENTS = frozenset({"HG", "HE", "HF", "HO", "HS"})


@dataclasses.dataclass
class _ParsedResidue:
    raw_chain: str
    res_num: int
    ins_code: str
    res_type: int
    res_name: str
    initial_chain_id: int
    heavy_coords: NDArray
    hydrogen_coords: NDArray
    heavy_alt_rank: dict[int, tuple[int, str]]
    h_alt_rank: dict[int, tuple[int, str]]
    ter_after: bool = False


def make_intermediate_path(output_path: str | Path, suffix: str) -> Path:
    path = Path(output_path)
    if not suffix:
        return path
    return path.with_name(f"{path.stem}_{suffix}{path.suffix}")


def pdb_atom_record_is_ca(pdb_atom_record: str) -> bool:
    return pdb_atom_record[12:16].strip() == "CA"


def cif_atom_record_is_ca(cif_atom_record: dict) -> bool:
    atom_id = cif_atom_record.get("_atom_site.auth_atom_id") or cif_atom_record.get(
        "_atom_site.label_atom_id", ""
    )
    return atom_id.strip() == "CA"


def count_ca_in_cif_atom_records(atom_records) -> int:
    return sum(1 for atom_record in atom_records if cif_atom_record_is_ca(atom_record))


def count_ca_in_pdb_atom_records(atom_records) -> int:
    return sum(1 for atom_record in atom_records if pdb_atom_record_is_ca(atom_record))


def determine_loc_types(chain_ids: NDArray) -> NDArray:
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
    residue_types: NDArray, loc_types: NDArray, heavy_coordinates: NDArray
) -> NDArray:
    num_residues = len(residue_types)
    heavy_mask = np.full(num_residues, False, dtype=bool)
    cter_flag = LOC_TYPE_ENCODER["CTER"]
    for residue in range(num_residues):
        num_atoms = len(HEAVY_ATOM_TYPE_DECODER[residue_types[residue]])
        if loc_types[residue] & cter_flag == cter_flag:
            heavy_mask[residue] |= np.isnan(heavy_coordinates[residue, 0:num_atoms]).any()
        else:
            heavy_mask[residue] |= np.isnan(heavy_coordinates[residue, 0:4]).any()
            heavy_mask[residue] |= np.isnan(heavy_coordinates[residue, 5:num_atoms]).any()

    return heavy_mask


def determine_hydrogen_mask(
    residue_types: NDArray, loc_types: NDArray, hydrogen_coordinates: NDArray
) -> NDArray:
    num_residues = len(residue_types)
    hydrogen_mask = np.full(num_residues, False, dtype=bool)
    nter_flag = LOC_TYPE_ENCODER["NTER"]
    for residue in range(num_residues):
        num_atoms = len(HYDROGEN_ATOM_TYPE_DECODER[residue_types[residue]])
        residue_name = RESIDUE_TYPE_DECODER[residue_types[residue]]
        if residue_name == "HIS":
            if loc_types[residue] & nter_flag == nter_flag:
                hydrogen_mask[residue] |= np.isnan(hydrogen_coordinates[residue, 0:3]).any()
                hydrogen_mask[residue] |= np.isnan(hydrogen_coordinates[residue, 4:7]).any()
                hydrogen_mask[residue] |= np.isnan(hydrogen_coordinates[residue, 8:10]).any()
                hydrogen_mask[residue] |= (
                    np.isnan(hydrogen_coordinates[residue, 7:8]).any()
                    & np.isnan(hydrogen_coordinates[residue, 10:num_atoms]).any()
                )
            else:
                hydrogen_mask[residue] |= np.isnan(hydrogen_coordinates[residue, 3:7]).any()
                hydrogen_mask[residue] |= np.isnan(hydrogen_coordinates[residue, 8:10]).any()
                hydrogen_mask[residue] |= (
                    np.isnan(hydrogen_coordinates[residue, 7:8]).any()
                    & np.isnan(hydrogen_coordinates[residue, 10:num_atoms]).any()
                )
        elif residue_name == "PRO":
            if loc_types[residue] & nter_flag == nter_flag:
                hydrogen_mask[residue] |= np.isnan(hydrogen_coordinates[residue, 0:num_atoms]).any()
            else:
                hydrogen_mask[residue] |= np.isnan(hydrogen_coordinates[residue, 2:num_atoms]).any()
        else:
            if loc_types[residue] & nter_flag == nter_flag:
                hydrogen_mask[residue] |= np.isnan(hydrogen_coordinates[residue, 0:3]).any()
                hydrogen_mask[residue] |= np.isnan(hydrogen_coordinates[residue, 4:num_atoms]).any()
            else:
                hydrogen_mask[residue] |= np.isnan(hydrogen_coordinates[residue, 3:num_atoms]).any()

    return hydrogen_mask


def _altloc_rank(alt_loc: str) -> tuple[int, str]:
    if alt_loc in (" ", ".", "?"):
        return (0, "")
    if alt_loc == "A":
        return (1, "A")
    return (2, alt_loc)


def _is_hydrogen_hetatm(atom_name: str, element: str) -> bool:
    elem = element.strip().upper()
    if elem:
        return elem in ("H", "D")
    stripped = atom_name.strip().lstrip("0123456789").upper()
    return stripped.startswith("H") and stripped not in _NON_HYDROGEN_H_ELEMENTS


def _insert_atom(
    res: _ParsedResidue,
    atom_name: str,
    alt_loc: str,
    x: float,
    y: float,
    z: float,
    res_idx: int,
    log: Logger,
) -> None:
    rank = _altloc_rank(alt_loc)
    res_name = res.res_name

    if atom_name.startswith("H"):
        new_atom_name = ALTERNATIVE_HYDROGEN_ATOM_NAME[res_name].get(atom_name, atom_name)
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
            res.hydrogen_coords[atom_type] = np.array([x, y, z], dtype=np.float32)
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
            res.heavy_coords[atom_type] = np.array([x, y, z], dtype=np.float32)


def _record_hetatm(
    hetatm_records: list[HetatmRecord],
    hetatm_by_key: dict[tuple[str, str, int, str, str], tuple[tuple[int, str], int]],
    rec: HetatmRecord,
) -> None:
    rank = _altloc_rank(rec.alt_loc)
    key = (rec.res_name, rec.chain_name, rec.res_num, rec.ins_code, rec.atom_name)
    existing = hetatm_by_key.get(key)
    if existing is not None:
        prev_rank, existing_idx = existing
        if rec.alt_loc not in (" ", ".", "?") or prev_rank != (0, ""):
            if rank < prev_rank:
                hetatm_records[existing_idx] = rec
                hetatm_by_key[key] = (rank, existing_idx)
            return
    idx = len(hetatm_records)
    hetatm_records.append(rec)
    hetatm_by_key[key] = (rank, idx)


def _assemble_system(
    residues: list[_ParsedResidue],
    cryst1: str | None,
    hetatm_records: list[HetatmRecord],
) -> System:
    num_residues = len(residues)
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
        chain_names = np.empty(num_residues, dtype=object)
        chain_names[:] = [r.raw_chain for r in residues]
        residue_numbers = np.array([r.res_num for r in residues], dtype=np.int32)
        insertion_codes = np.empty(num_residues, dtype=object)
        insertion_codes[:] = [r.ins_code for r in residues]
        ter_after_residue = np.array([r.ter_after for r in residues], dtype=bool)

        chain_offset = 0
        chain_ids[0] = orig_chain_ids[0]
        for i in range(1, num_residues):
            same_orig_chain = orig_chain_ids[i] == orig_chain_ids[i - 1]
            if not same_orig_chain:
                ter_after_residue[i - 1] = True
            else:
                ca_prev = heavy_coordinates[i - 1, _CA_SLOT]
                ca_curr = heavy_coordinates[i, _CA_SLOT]
                if np.isfinite(ca_prev).all() and np.isfinite(ca_curr).all():
                    if float(np.linalg.norm(ca_curr - ca_prev)) > _CA_CHAIN_BREAK_THRESHOLD:
                        chain_offset += 1
                        ter_after_residue[i - 1] = True
            chain_ids[i] = orig_chain_ids[i] + chain_offset
        ter_after_residue[-1] = True

        loc_types = determine_loc_types(chain_ids)
        heavy_mask = determine_heavy_mask(residue_types, loc_types, heavy_coordinates)
        hydrogen_mask = determine_hydrogen_mask(residue_types, loc_types, hydrogen_coordinates)

    hetatm_coords_list = [
        [rec.x, rec.y, rec.z]
        for rec in hetatm_records
        if not _is_hydrogen_hetatm(rec.atom_name, rec.element)
    ]
    hetatm_records_out = hetatm_records if hetatm_records else None
    hetatm_coords_out = (
        np.asarray(hetatm_coords_list, dtype=np.float32) if hetatm_coords_list else None
    )

    return System(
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
        hetatm_records=hetatm_records_out,
        hetatm_coordinates=hetatm_coords_out,
    )


def system_from_pdb_path(pdb_path: Path | str, logger: Logger | None = None) -> System:
    log = logger if logger is not None else _LOGGER
    cryst1: str | None = None
    residues: list[_ParsedResidue] = []
    hetatm_records: list[HetatmRecord] = []
    hetatm_by_key: dict[tuple[str, str, int, str, str], tuple[tuple[int, str], int]] = {}

    seen_model = False
    in_first_model = True
    extra_models = 0

    force_new_chain = False
    current_chain_key: str | None = None
    current_res_key: tuple[str, int, str] | None = None
    chain_counter: int | None = None

    with open(pdb_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("CRYST1"):
                if cryst1 is None:
                    cryst1 = line.rstrip("\r\n")
                continue
            if line.startswith("MODEL"):
                if not seen_model:
                    seen_model = True
                    in_first_model = True
                else:
                    extra_models += 1
                    in_first_model = False
                continue
            if line.startswith("ENDMDL"):
                if seen_model and in_first_model:
                    in_first_model = False
                continue

            if seen_model and not in_first_model:
                continue

            if line.startswith("TER"):
                if residues:
                    residues[-1].ter_after = True
                force_new_chain = True
                current_res_key = None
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
            x = float(padded[30:38])
            y = float(padded[38:46])
            z = float(padded[46:54])

            is_poly_mse = is_hetatm and raw_res_name == "MSE"
            if is_atom or is_poly_mse:
                res_num = int(res_num_str)
                res_name = ALTERNATIVE_RESIDUE_NAME.get(raw_res_name, raw_res_name)
                res_type = RESIDUE_TYPE_ENCODER.get(res_name)
                if res_type is None:
                    raise ValueError(f"Unsupported residue name: '{raw_res_name}'")

                new_chain = (
                    force_new_chain
                    or current_chain_key is None
                    or raw_chain != current_chain_key
                )
                res_key = (raw_chain, res_num, ins_code)
                new_residue = new_chain or (res_key != current_res_key)

                if new_chain:
                    if residues and not residues[-1].ter_after:
                        residues[-1].ter_after = True
                    chain_counter = 0 if chain_counter is None else chain_counter + 1
                    current_chain_key = raw_chain
                    force_new_chain = False

                if new_residue:
                    current_res_key = res_key
                    res_idx = len(residues)
                    if res_name != raw_res_name:
                        log.warning(f"Renaming {raw_res_name}:{res_idx} to {res_name}:{res_idx}")
                    residues.append(
                        _ParsedResidue(
                            raw_chain=raw_chain,
                            res_num=res_num,
                            ins_code=ins_code,
                            res_type=res_type,
                            res_name=res_name,
                            initial_chain_id=chain_counter,
                            heavy_coords=np.full((NUM_HEAVY_SLOTS, 3), np.nan, dtype=np.float32),
                            hydrogen_coords=np.full(
                                (NUM_HYDROGEN_SLOTS, 3), np.nan, dtype=np.float32
                            ),
                            heavy_alt_rank={},
                            h_alt_rank={},
                        )
                    )

                res_idx = len(residues) - 1
                _insert_atom(residues[res_idx], atom_name, alt_loc, x, y, z, res_idx, log)
            else:
                res_num = int(res_num_str) if res_num_str else 0
                occ_str = padded[54:60].strip()
                bfac_str = padded[60:66].strip()
                occupancy = float(occ_str) if occ_str else 1.0
                b_factor = float(bfac_str) if bfac_str else 0.0
                element = padded[76:78].strip()
                charge = padded[78:80].strip()
                _record_hetatm(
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
                    ),
                )

    if extra_models > 0:
        log.warning(
            f"Input PDB contains {1 + extra_models} models; only the first MODEL was parsed."
        )

    return _assemble_system(residues, cryst1, hetatm_records)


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


def _format_cif_field(value: str) -> str:
    if not value:
        return "."
    if any(ch.isspace() for ch in value) or "'" in value or '"' in value:
        if '"' not in value:
            return f'"{value}"'
        if "'" not in value:
            return f"'{value}'"
        return '"' + value.replace('"', "") + '"'
    return value


def system_from_cif_path(cif_path: Path | str, logger: Logger | None = None) -> System:
    log = logger if logger is not None else _LOGGER
    residues: list[_ParsedResidue] = []
    hetatm_records: list[HetatmRecord] = []
    hetatm_by_key: dict[tuple[str, str, int, str, str], tuple[tuple[int, str], int]] = {}

    headers: list[str] = []
    col_idx: dict[str, int] = {}
    reading_headers = False
    in_atom_loop = False

    first_model: str | None = None
    extra_models_seen: set[str] = set()

    current_chain_key: str | None = None
    current_res_key: tuple[str, int, str] | None = None
    chain_counter: int | None = None

    with open(cif_path, encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                if in_atom_loop and not reading_headers:
                    in_atom_loop = False
                continue

            if stripped == "loop_":
                headers = []
                col_idx = {}
                reading_headers = True
                in_atom_loop = False
                continue

            if stripped.startswith("data_"):
                headers = []
                col_idx = {}
                reading_headers = False
                in_atom_loop = False
                continue

            if stripped.startswith("_"):
                if reading_headers:
                    tag = stripped.split()[0]
                    col_idx[tag] = len(headers)
                    headers.append(tag)
                    if tag.startswith("_atom_site."):
                        in_atom_loop = True
                else:
                    in_atom_loop = False
                continue

            reading_headers = False
            if not in_atom_loop:
                continue

            values = _tokenize_cif_row(stripped)
            if len(values) != len(headers):
                continue

            def _get(col: str, default: str = "") -> str:
                c = col_idx.get(col)
                if c is None:
                    return default
                val = values[c]
                if val in (".", "?"):
                    return default
                return val

            group_pdb = _get("_atom_site.group_PDB", "ATOM")
            if group_pdb not in ("ATOM", "HETATM"):
                continue

            model_num = _get("_atom_site.pdbx_PDB_model_num", "1")
            if first_model is None:
                first_model = model_num
            elif model_num != first_model:
                extra_models_seen.add(model_num)
                continue

            atom_name = _get("_atom_site.auth_atom_id") or _get("_atom_site.label_atom_id")
            raw_res_name = _get("_atom_site.auth_comp_id") or _get("_atom_site.label_comp_id")
            raw_chain = (
                _get("_atom_site.auth_asym_id") or _get("_atom_site.label_asym_id") or " "
            )
            seq_str = _get("_atom_site.auth_seq_id") or _get("_atom_site.label_seq_id")
            label_seq_raw = _get("_atom_site.label_seq_id", "")
            alt_raw = _get("_atom_site.label_alt_id", " ")
            alt_loc = alt_raw[0] if alt_raw else " "
            ins_raw = _get("_atom_site.pdbx_PDB_ins_code", " ")
            ins_code = ins_raw[0] if ins_raw else " "

            x = float(_get("_atom_site.Cartn_x", "0.0"))
            y = float(_get("_atom_site.Cartn_y", "0.0"))
            z = float(_get("_atom_site.Cartn_z", "0.0"))

            is_poly_mse = (
                group_pdb == "HETATM"
                and raw_res_name == "MSE"
                and (label_seq_raw != "" or "_atom_site.label_seq_id" not in col_idx)
            )
            if group_pdb == "ATOM" or is_poly_mse:
                res_num = int(seq_str)
                res_name = ALTERNATIVE_RESIDUE_NAME.get(raw_res_name, raw_res_name)
                res_type = RESIDUE_TYPE_ENCODER.get(res_name)
                if res_type is None:
                    raise ValueError(f"Unsupported residue name: '{raw_res_name}'")

                new_chain = current_chain_key is None or raw_chain != current_chain_key
                res_key = (raw_chain, res_num, ins_code)
                new_residue = new_chain or (res_key != current_res_key)

                if new_chain:
                    if residues and not residues[-1].ter_after:
                        residues[-1].ter_after = True
                    chain_counter = 0 if chain_counter is None else chain_counter + 1
                    current_chain_key = raw_chain

                if new_residue:
                    current_res_key = res_key
                    res_idx = len(residues)
                    if res_name != raw_res_name:
                        log.warning(f"Renaming {raw_res_name}:{res_idx} to {res_name}:{res_idx}")
                    residues.append(
                        _ParsedResidue(
                            raw_chain=raw_chain,
                            res_num=res_num,
                            ins_code=ins_code,
                            res_type=res_type,
                            res_name=res_name,
                            initial_chain_id=chain_counter,
                            heavy_coords=np.full((NUM_HEAVY_SLOTS, 3), np.nan, dtype=np.float32),
                            hydrogen_coords=np.full(
                                (NUM_HYDROGEN_SLOTS, 3), np.nan, dtype=np.float32
                            ),
                            heavy_alt_rank={},
                            h_alt_rank={},
                        )
                    )

                res_idx = len(residues) - 1
                _insert_atom(residues[res_idx], atom_name, alt_loc, x, y, z, res_idx, log)
            else:
                res_num = int(seq_str) if seq_str else 0
                occupancy = float(_get("_atom_site.occupancy", "1.0"))
                b_factor = float(_get("_atom_site.B_iso_or_equiv", "0.0"))
                element = _get("_atom_site.type_symbol", "")
                charge = _get("_atom_site.pdbx_formal_charge", "")
                _record_hetatm(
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
                    ),
                )

    if extra_models_seen:
        log.warning(
            f"Input mmCIF contains {1 + len(extra_models_seen)} models; "
            f"only the first model ({first_model}) was parsed."
        )

    return _assemble_system(residues, None, hetatm_records)


def chain_id_generator():
    chars = string.ascii_uppercase + string.ascii_lowercase + string.digits
    for length in itertools.count(1):
        for combo in itertools.product(chars, repeat=length):
            yield "".join(combo)


def _format_pdb_resnum(res_num: int) -> int:
    if -999 <= res_num <= 9999:
        return res_num
    if res_num > 9999:
        return ((res_num - 1) % 9999) + 1
    return -(((-res_num - 1) % 999) + 1)


def write_pdb_from_system(pdb_path: pathlib.Path | str, system: System) -> None:
    chain_names_gen = chain_id_generator()
    with open(pdb_path, "w", encoding="utf-8") as pdb:
        if system.cryst1 is not None:
            pdb.write(f"{system.cryst1.rstrip()}\n")

        atom_id = 0
        residue_id = 0
        current_chain_id = None
        fallback_chain = next(chain_names_gen)

        for idx in range(len(system)):
            chain_id = system.chain_ids[idx]
            if current_chain_id is None:
                current_chain_id = chain_id
            elif current_chain_id != chain_id:
                current_chain_id = chain_id
                pdb.write("TER\n")
                residue_id = 0
                fallback_chain = next(chain_names_gen)

            residue_type = int(system.residue_types[idx])
            residue_name = RESIDUE_TYPE_DECODER[residue_type]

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

            heavy_coords = system.heavy_coordinates[idx]
            for atom_type, atom_coordinates in enumerate(heavy_coords):
                if np.isnan(atom_coordinates).any():
                    continue
                x, y, z = atom_coordinates
                atom_name = HEAVY_ATOM_TYPE_DECODER[residue_type][atom_type]
                serial = (atom_id % 99999) + 1
                pdb.write(
                    f"ATOM  {serial:>5} {atom_name:<4} {residue_name:<3} "
                    f"{chain_char}{res_num_fmt:>4}{ins_char}   "
                    f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00          {atom_name[0]:>2}  \n"
                )
                atom_id += 1

            hydrogen_coords = system.hydrogen_coordinates[idx]
            for atom_type, atom_coordinates in enumerate(hydrogen_coords):
                if np.isnan(atom_coordinates).any():
                    continue
                x, y, z = atom_coordinates
                atom_name = HYDROGEN_ATOM_TYPE_DECODER[residue_type][atom_type]
                serial = (atom_id % 99999) + 1
                pdb.write(
                    f"ATOM  {serial:>5} {atom_name:<4} {residue_name:<3} "
                    f"{chain_char}{res_num_fmt:>4}{ins_char}   "
                    f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00          {atom_name[0]:>2}  \n"
                )
                atom_id += 1

            residue_id += 1

        if len(system) > 0:
            pdb.write("TER\n")

        if system.hetatm_records:
            for rec in system.hetatm_records:
                serial = (atom_id % 99999) + 1
                res_num_fmt = _format_pdb_resnum(int(rec.res_num))
                chain_char = rec.chain_name[0] if rec.chain_name else " "
                ins_char = rec.ins_code[0] if rec.ins_code else " "
                alt_char = rec.alt_loc[0] if rec.alt_loc else " "
                elem_str = (rec.element or (rec.atom_name[0] if rec.atom_name else " "))[:2]
                charge_str = (rec.charge or "")[:2]
                atom_field = (
                    f"{rec.atom_name:<4}"
                    if len(rec.atom_name) >= 4 or len(elem_str) == 2
                    else f" {rec.atom_name:<3}"
                )
                pdb.write(
                    f"HETATM{serial:>5} {atom_field}{alt_char}{rec.res_name:<3} "
                    f"{chain_char}{res_num_fmt:>4}{ins_char}   "
                    f"{rec.x:>8.3f}{rec.y:>8.3f}{rec.z:>8.3f}"
                    f"{rec.occupancy:>6.2f}{rec.b_factor:>6.2f}          "
                    f"{elem_str:>2}{charge_str:<2}\n"
                )
                atom_id += 1

        pdb.write("END\n")


def write_cif_from_system(pdb_path: pathlib.Path | str, system: System) -> None:
    chain_names_gen = chain_id_generator()
    with open(pdb_path, "w", encoding="utf-8") as cif:
        cif.write(
            "data_\n"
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
        atom_id = 0
        model_id = 0
        residue_id = 0
        current_chain_id = None
        fallback_chain = next(chain_names_gen)

        for idx in range(len(system)):
            chain_id = system.chain_ids[idx]
            if current_chain_id is None:
                current_chain_id = chain_id
            elif current_chain_id != chain_id:
                current_chain_id = chain_id
                residue_id = 0
                fallback_chain = next(chain_names_gen)

            residue_type = int(system.residue_types[idx])
            residue_name = RESIDUE_TYPE_DECODER[residue_type]

            if system.chain_names is not None:
                raw_chain = str(system.chain_names[idx]).strip()
                chain_c = _format_cif_field(raw_chain if raw_chain else ".")
            else:
                chain_c = fallback_chain

            label_seq = residue_id + 1
            if system.residue_numbers is not None:
                auth_seq = int(system.residue_numbers[idx])
            else:
                auth_seq = label_seq

            if system.insertion_codes is not None and system.insertion_codes[idx]:
                ins_raw = str(system.insertion_codes[idx]).strip()
                ins_c = _format_cif_field(ins_raw if ins_raw else ".")
            else:
                ins_c = "."

            heavy_coords = system.heavy_coordinates[idx]
            for atom_type, atom_coordinates in enumerate(heavy_coords):
                if np.isnan(atom_coordinates).any():
                    continue
                x, y, z = atom_coordinates
                atom_name = HEAVY_ATOM_TYPE_DECODER[residue_type][atom_type]
                cif.write(
                    f"ATOM  {(atom_id + 1):>5} {atom_name[0]:<3} {atom_name:<4} . "
                    f"{residue_name:<4} {chain_c:<1} ? {label_seq:>5} {ins_c} "
                    f"{x:10.4f} {y:10.4f} {z:10.4f}  1.0  0.0  ?  ?  ?  ?  ?  .  "
                    f"{auth_seq:>5} {residue_name:<4} {chain_c:<1} {atom_name:>4} {(model_id + 1):>5}\n"
                )
                atom_id += 1

            hydrogen_coords = system.hydrogen_coordinates[idx]
            for atom_type, atom_coordinates in enumerate(hydrogen_coords):
                if np.isnan(atom_coordinates).any():
                    continue
                x, y, z = atom_coordinates
                atom_name = HYDROGEN_ATOM_TYPE_DECODER[residue_type][atom_type]
                cif.write(
                    f"ATOM  {(atom_id + 1):>5} {atom_name[0]:<3} {atom_name:<4} . "
                    f"{residue_name:<4} {chain_c:<1} ? {label_seq:>5} {ins_c} "
                    f"{x:10.4f} {y:10.4f} {z:10.4f}  1.0  0.0  ?  ?  ?  ?  ?  .  "
                    f"{auth_seq:>5} {residue_name:<4} {chain_c:<1} {atom_name:>4} {(model_id + 1):>5}\n"
                )
                atom_id += 1

            residue_id += 1

        if system.hetatm_records:
            for rec in system.hetatm_records:
                elem = _format_cif_field(
                    rec.element.strip() or (rec.atom_name[0] if rec.atom_name else "X")
                )
                alt_c = _format_cif_field(rec.alt_loc.strip() or ".")
                atom_name_c = _format_cif_field(rec.atom_name.strip() or ".")
                res_name_c = _format_cif_field(rec.res_name.strip() or ".")
                chain_c = _format_cif_field(rec.chain_name.strip() or ".")
                ins_c = _format_cif_field(rec.ins_code.strip() or ".")
                charge_c = _format_cif_field(rec.charge.strip() or ".")
                cif.write(
                    f"HETATM {(atom_id + 1):>5} {elem:<3} {atom_name_c:<4} {alt_c} "
                    f"{res_name_c:<4} {chain_c:<1} ?     . {ins_c} "
                    f"{rec.x:10.4f} {rec.y:10.4f} {rec.z:10.4f} "
                    f"{rec.occupancy:5.2f} {rec.b_factor:5.2f}  ?  ?  ?  ?  ?  {charge_c}  "
                    f"{int(rec.res_num):>5} {res_name_c:<4} {chain_c:<1} "
                    f"{atom_name_c:>4} {(model_id + 1):>5}\n"
                )
                atom_id += 1
