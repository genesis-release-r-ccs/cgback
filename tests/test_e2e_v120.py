"""Opaque-box E2E test suite for CGBack v1.2.0 (Tiers 1-4, Features F1-F6).

All physical-invariant verifiers and PDB/mmCIF parsers in this module are
completely independent implementations built strictly on Python stdlib,
NumPy, and scipy.spatial.cKDTree. Zero imports from cgback.* appear at
module top-level so collection works cleanly across milestones, and no
verification oracle ever imports cgback.clash, cgback.penetration,
cgback.hydrogen, cgback.parser, or cgback.topology.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import types
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"


# ---------------------------------------------------------------------------
# Independent Opaque-Box PDB & mmCIF Parsers
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class AtomRecord:
    record_type: str  # "ATOM" or "HETATM"
    serial: int
    name: str
    altloc: str
    resname: str
    chain: str
    resseq: int
    icode: str
    coords: np.ndarray
    occupancy: float
    bfactor: float
    element: str
    model_num: int
    chain_segment: int


@dataclasses.dataclass
class ResidueRecord:
    chain_segment: int
    chain: str
    resseq: int
    icode: str
    resname: str
    model_num: int
    atoms: dict[str, np.ndarray]
    atom_records: dict[str, AtomRecord]


@dataclasses.dataclass
class ParsedStructure:
    atoms: list[AtomRecord]
    residues: list[ResidueRecord]
    hetatms: list[AtomRecord]
    cryst1: list[str]
    ters: list[int]
    num_models: int
    raw_text: str


def _safe_int(val: str, default: int = 0) -> int:
    s = val.strip()
    if not s or s in (".", "?"):
        return default
    try:
        return int(s)
    except ValueError:
        try:
            return int(s, 16)
        except ValueError:
            return default


def _safe_float(val: str, default: float = 0.0) -> float:
    s = val.strip()
    if not s or s in (".", "?"):
        return default
    return float(s)


def _altloc_rank(altloc: str) -> int:
    if altloc == " ":
        return 0
    if altloc == "A":
        return 1
    return 2


def _group_residues(atom_records: list[AtomRecord]) -> list[ResidueRecord]:
    residues: list[ResidueRecord] = []
    index_map: dict[tuple[int, str, int, str, str, int], int] = {}
    for rec in atom_records:
        if rec.record_type != "ATOM":
            continue
        key = (
            rec.chain_segment,
            rec.chain,
            rec.resseq,
            rec.icode,
            rec.resname,
            rec.model_num,
        )
        if key not in index_map:
            index_map[key] = len(residues)
            residues.append(
                ResidueRecord(
                    chain_segment=rec.chain_segment,
                    chain=rec.chain,
                    resseq=rec.resseq,
                    icode=rec.icode,
                    resname=rec.resname,
                    model_num=rec.model_num,
                    atoms={},
                    atom_records={},
                )
            )
        r = residues[index_map[key]]
        if rec.name not in r.atoms:
            r.atoms[rec.name] = rec.coords
            r.atom_records[rec.name] = rec
        else:
            existing_alt = r.atom_records[rec.name].altloc
            if _altloc_rank(rec.altloc) < _altloc_rank(existing_alt):
                r.atoms[rec.name] = rec.coords
                r.atom_records[rec.name] = rec
    return residues


def parse_pdb(path: Path | str) -> ParsedStructure:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    atoms: list[AtomRecord] = []
    hetatms: list[AtomRecord] = []
    cryst1: list[str] = []
    ters: list[int] = []
    model_count = 0
    current_model = 1
    chain_segment = 0
    saw_atom_in_seg = False
    prev_atom_chain: str | None = None

    for line_idx, line in enumerate(text.splitlines()):
        rec = line[:6].strip()
        if rec == "CRYST1":
            cryst1.append(line.rstrip("\r\n"))
        elif rec == "MODEL":
            model_count += 1
            parts = line.split()
            current_model = _safe_int(parts[1], model_count) if len(parts) > 1 else model_count
            chain_segment += 1
            saw_atom_in_seg = False
            prev_atom_chain = None
        elif rec == "TER":
            ters.append(line_idx)
            if saw_atom_in_seg:
                chain_segment += 1
                saw_atom_in_seg = False
                prev_atom_chain = None
        elif rec in ("ATOM", "HETATM"):
            padded = line.ljust(80)
            serial = _safe_int(padded[6:11], len(atoms) + len(hetatms) + 1)
            name = padded[12:16].strip()
            altloc = padded[16]
            resname = padded[17:20].strip()
            chain = padded[21]
            resseq = _safe_int(padded[22:26], 0)
            icode = padded[26]
            coords = np.array(
                [
                    float(padded[30:38]),
                    float(padded[38:46]),
                    float(padded[46:54]),
                ],
                dtype=np.float64,
            )
            occ = _safe_float(padded[54:60], 1.0)
            bfac = _safe_float(padded[60:66], 0.0)
            elem = padded[76:78].strip()
            if rec == "ATOM":
                if saw_atom_in_seg and prev_atom_chain is not None and chain != prev_atom_chain:
                    chain_segment += 1
                prev_atom_chain = chain
                saw_atom_in_seg = True
            ar = AtomRecord(
                record_type=rec,
                serial=serial,
                name=name,
                altloc=altloc,
                resname=resname,
                chain=chain,
                resseq=resseq,
                icode=icode,
                coords=coords,
                occupancy=occ,
                bfactor=bfac,
                element=elem,
                model_num=current_model,
                chain_segment=chain_segment,
            )
            if rec == "ATOM":
                atoms.append(ar)
            else:
                hetatms.append(ar)

    residues = _group_residues(atoms)
    num_models = max(model_count, 1) if (atoms or hetatms or model_count > 0) else 0
    return ParsedStructure(
        atoms=atoms,
        residues=residues,
        hetatms=hetatms,
        cryst1=cryst1,
        ters=ters,
        num_models=num_models,
        raw_text=text,
    )


def _tokenize_cif_line(line: str) -> list[str]:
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


def parse_cif(path: Path | str) -> ParsedStructure:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    atoms: list[AtomRecord] = []
    hetatms: list[AtomRecord] = []
    models_seen: set[int] = set()

    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].strip()
        if stripped == "loop_":
            i += 1
            headers: list[str] = []
            while i < n and lines[i].strip().startswith("_"):
                headers.append(lines[i].strip())
                i += 1
            if headers and any(h.startswith("_atom_site.") for h in headers):
                col_idx = {h: idx for idx, h in enumerate(headers)}
                prev_chain_key: tuple[str, str] | None = None
                prev_model: int | None = None
                chain_segment = 0
                while i < n:
                    row_line = lines[i].strip()
                    if (
                        not row_line
                        or row_line.startswith("#")
                        or row_line == "loop_"
                        or row_line.startswith("_")
                        or row_line.startswith("data_")
                    ):
                        break
                    tokens = _tokenize_cif_line(row_line)
                    if len(tokens) < len(headers):
                        i += 1
                        continue

                    def _get(col: str, default: str = "") -> str:
                        idx = col_idx.get(col)
                        if idx is None or idx >= len(tokens):
                            return default
                        v = tokens[idx]
                        return default if v in (".", "?") else v

                    group_pdb = _get("_atom_site.group_PDB", "ATOM")
                    serial = _safe_int(_get("_atom_site.id", "0"), len(atoms) + len(hetatms) + 1)
                    elem = _get("_atom_site.type_symbol", "")
                    atom_name = _get("_atom_site.auth_atom_id") or _get("_atom_site.label_atom_id")
                    alt_raw = _get("_atom_site.label_alt_id", " ")
                    altloc = alt_raw[0] if alt_raw else " "
                    resname = _get("_atom_site.auth_comp_id") or _get("_atom_site.label_comp_id")
                    label_asym = _get("_atom_site.label_asym_id")
                    auth_asym = _get("_atom_site.auth_asym_id")
                    chain = auth_asym or label_asym or " "
                    chain_key = (label_asym, auth_asym)
                    seq_str = _get("_atom_site.auth_seq_id") or _get("_atom_site.label_seq_id") or "0"
                    resseq = _safe_int(seq_str, 0)
                    ins_raw = _get("_atom_site.pdbx_PDB_ins_code", " ")
                    icode = ins_raw[0] if ins_raw else " "
                    x = float(_get("_atom_site.Cartn_x", "0.0"))
                    y = float(_get("_atom_site.Cartn_y", "0.0"))
                    z = float(_get("_atom_site.Cartn_z", "0.0"))
                    occ = _safe_float(_get("_atom_site.occupancy", "1.0"), 1.0)
                    bfac = _safe_float(_get("_atom_site.B_iso_or_equiv", "0.0"), 0.0)
                    model_num = _safe_int(_get("_atom_site.pdbx_PDB_model_num", "1"), 1)
                    models_seen.add(model_num)

                    if group_pdb == "ATOM":
                        if (prev_chain_key is not None and chain_key != prev_chain_key) or (
                            prev_model is not None and model_num != prev_model
                        ):
                            chain_segment += 1
                        prev_chain_key = chain_key
                        prev_model = model_num

                    ar = AtomRecord(
                        record_type=group_pdb,
                        serial=serial,
                        name=atom_name,
                        altloc=altloc,
                        resname=resname,
                        chain=chain,
                        resseq=resseq,
                        icode=icode,
                        coords=np.array([x, y, z], dtype=np.float64),
                        occupancy=occ,
                        bfactor=bfac,
                        element=elem,
                        model_num=model_num,
                        chain_segment=chain_segment,
                    )
                    if group_pdb == "ATOM":
                        atoms.append(ar)
                    elif group_pdb == "HETATM":
                        hetatms.append(ar)
                    i += 1
                continue
        i += 1

    residues = _group_residues(atoms)
    num_models = len(models_seen) if models_seen else (1 if (atoms or hetatms) else 0)
    return ParsedStructure(
        atoms=atoms,
        residues=residues,
        hetatms=hetatms,
        cryst1=[],
        ters=[],
        num_models=num_models,
        raw_text=text,
    )


def parse_structure(path: Path | str) -> ParsedStructure:
    p = Path(path)
    if p.suffix.lower() == ".cif":
        return parse_cif(p)
    return parse_pdb(p)


# ---------------------------------------------------------------------------
# Independent Physical-Invariant Oracles
# ---------------------------------------------------------------------------

_BACKBONE_HEAVY = frozenset({"N", "CA", "C", "O", "OXT"})

_RING_VERTICES: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "PHE": [("PHE", ("CG", "CD1", "CE1", "CZ", "CE2", "CD2"))],
    "TYR": [("TYR", ("CG", "CD1", "CE1", "CZ", "CE2", "CD2"))],
    "HIS": [("HIS", ("CG", "ND1", "CE1", "NE2", "CD2"))],
    "PRO": [("PRO", ("N", "CA", "CB", "CG", "CD"))],
    "TRP": [
        ("TRP5", ("CG", "CD1", "NE1", "CE2", "CD2")),
        ("TRP6", ("CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3")),
    ],
}

_BACKBONE_HEAVY_BONDS: tuple[tuple[str, str], ...] = (
    ("N", "CA"),
    ("CA", "C"),
    ("C", "O"),
    ("C", "OXT"),
)

_SIDECHAIN_HEAVY_BONDS: dict[str, tuple[tuple[str, str], ...]] = {
    "ALA": (("CA", "CB"),),
    "ARG": (
        ("CA", "CB"),
        ("CB", "CG"),
        ("CG", "CD"),
        ("CD", "NE"),
        ("NE", "CZ"),
        ("CZ", "NH1"),
        ("CZ", "NH2"),
    ),
    "ASN": (("CA", "CB"), ("CB", "CG"), ("CG", "OD1"), ("CG", "ND2")),
    "ASP": (("CA", "CB"), ("CB", "CG"), ("CG", "OD1"), ("CG", "OD2")),
    "CYS": (("CA", "CB"), ("CB", "SG")),
    "CYX": (("CA", "CB"), ("CB", "SG")),
    "GLN": (
        ("CA", "CB"),
        ("CB", "CG"),
        ("CG", "CD"),
        ("CD", "OE1"),
        ("CD", "NE2"),
    ),
    "GLU": (
        ("CA", "CB"),
        ("CB", "CG"),
        ("CG", "CD"),
        ("CD", "OE1"),
        ("CD", "OE2"),
    ),
    "GLY": (),
    "HIS": (
        ("CA", "CB"),
        ("CB", "CG"),
        ("CG", "ND1"),
        ("CG", "CD2"),
        ("ND1", "CE1"),
        ("CD2", "NE2"),
        ("CE1", "NE2"),
    ),
    "ILE": (("CA", "CB"), ("CB", "CG1"), ("CB", "CG2"), ("CG1", "CD1")),
    "LEU": (("CA", "CB"), ("CB", "CG"), ("CG", "CD1"), ("CG", "CD2")),
    "LYS": (("CA", "CB"), ("CB", "CG"), ("CG", "CD"), ("CD", "CE"), ("CE", "NZ")),
    "MET": (("CA", "CB"), ("CB", "CG"), ("CG", "SD"), ("SD", "CE")),
    "PHE": (
        ("CA", "CB"),
        ("CB", "CG"),
        ("CG", "CD1"),
        ("CG", "CD2"),
        ("CD1", "CE1"),
        ("CD2", "CE2"),
        ("CE1", "CZ"),
        ("CE2", "CZ"),
    ),
    "PRO": (("CA", "CB"), ("CB", "CG"), ("CG", "CD"), ("CD", "N")),
    "SER": (("CA", "CB"), ("CB", "OG")),
    "THR": (("CA", "CB"), ("CB", "OG1"), ("CB", "CG2")),
    "TRP": (
        ("CA", "CB"),
        ("CB", "CG"),
        ("CG", "CD1"),
        ("CG", "CD2"),
        ("CD1", "NE1"),
        ("NE1", "CE2"),
        ("CE2", "CD2"),
        ("CE2", "CZ2"),
        ("CD2", "CE3"),
        ("CZ2", "CH2"),
        ("CE3", "CZ3"),
        ("CH2", "CZ3"),
    ),
    "TYR": (
        ("CA", "CB"),
        ("CB", "CG"),
        ("CG", "CD1"),
        ("CG", "CD2"),
        ("CD1", "CE1"),
        ("CD2", "CE2"),
        ("CE1", "CZ"),
        ("CE2", "CZ"),
        ("CZ", "OH"),
    ),
    "VAL": (("CA", "CB"), ("CB", "CG1"), ("CB", "CG2")),
}

_COMMON_H_BONDS: dict[str, tuple[tuple[str, str], ...]] = {
    "ALA": (("CB", "HB1"), ("CB", "HB2"), ("CB", "HB3")),
    "ARG": (
        ("CB", "HB2"), ("CB", "HB3"),
        ("CG", "HG2"), ("CG", "HG3"),
        ("CD", "HD2"), ("CD", "HD3"),
        ("NE", "HE"),
        ("NH1", "HH11"), ("NH1", "HH12"),
        ("NH2", "HH21"), ("NH2", "HH22"),
    ),
    "ASN": (("CB", "HB2"), ("CB", "HB3"), ("ND2", "HD21"), ("ND2", "HD22")),
    "ASP": (("CB", "HB2"), ("CB", "HB3")),
    "CYS": (("CB", "HB2"), ("CB", "HB3"), ("SG", "HG")),
    "CYX": (("CB", "HB2"), ("CB", "HB3")),
    "GLN": (
        ("CB", "HB2"), ("CB", "HB3"),
        ("CG", "HG2"), ("CG", "HG3"),
        ("NE2", "HE21"), ("NE2", "HE22"),
    ),
    "GLU": (("CB", "HB2"), ("CB", "HB3"), ("CG", "HG2"), ("CG", "HG3")),
    "GLY": (),
    "HIS": (
        ("CB", "HB2"), ("CB", "HB3"),
        ("ND1", "HD1"), ("CE1", "HE1"), ("CD2", "HD2"), ("NE2", "HE2"),
    ),
    "ILE": (
        ("CB", "HB"),
        ("CG1", "HG12"), ("CG1", "HG13"),
        ("CG2", "HG21"), ("CG2", "HG22"), ("CG2", "HG23"),
        ("CD1", "HD11"), ("CD1", "HD12"), ("CD1", "HD13"),
    ),
    "LEU": (
        ("CB", "HB2"), ("CB", "HB3"),
        ("CG", "HG"),
        ("CD1", "HD11"), ("CD1", "HD12"), ("CD1", "HD13"),
        ("CD2", "HD21"), ("CD2", "HD22"), ("CD2", "HD23"),
    ),
    "LYS": (
        ("CB", "HB2"), ("CB", "HB3"),
        ("CG", "HG2"), ("CG", "HG3"),
        ("CD", "HD2"), ("CD", "HD3"),
        ("CE", "HE2"), ("CE", "HE3"),
        ("NZ", "HZ1"), ("NZ", "HZ2"), ("NZ", "HZ3"),
    ),
    "MET": (
        ("CB", "HB2"), ("CB", "HB3"),
        ("CG", "HG2"), ("CG", "HG3"),
        ("CE", "HE1"), ("CE", "HE2"), ("CE", "HE3"),
    ),
    "PHE": (
        ("CB", "HB2"), ("CB", "HB3"),
        ("CD1", "HD1"), ("CD2", "HD2"),
        ("CE1", "HE1"), ("CE2", "HE2"),
        ("CZ", "HZ"),
    ),
    "PRO": (("CB", "HB2"), ("CB", "HB3"), ("CG", "HG2"), ("CG", "HG3"), ("CD", "HD2"), ("CD", "HD3")),
    "SER": (("CB", "HB2"), ("CB", "HB3"), ("OG", "HG")),
    "THR": (
        ("CB", "HB"),
        ("OG1", "HG1"),
        ("CG2", "HG21"), ("CG2", "HG22"), ("CG2", "HG23"),
    ),
    "TRP": (
        ("CB", "HB2"), ("CB", "HB3"),
        ("CD1", "HD1"), ("NE1", "HE1"),
        ("CZ2", "HZ2"), ("CH2", "HH2"), ("CZ3", "HZ3"), ("CE3", "HE3"),
    ),
    "TYR": (
        ("CB", "HB2"), ("CB", "HB3"),
        ("CD1", "HD1"), ("CD2", "HD2"),
        ("CE1", "HE1"), ("CE2", "HE2"),
        ("OH", "HH"),
    ),
    "VAL": (
        ("CB", "HB"),
        ("CG1", "HG11"), ("CG1", "HG12"), ("CG1", "HG13"),
        ("CG2", "HG21"), ("CG2", "HG22"), ("CG2", "HG23"),
    ),
}

_BACKBONE_H_BONDS: tuple[tuple[str, str], ...] = (
    ("N", "H"),
    ("N", "H1"),
    ("N", "H2"),
    ("N", "H3"),
    ("CA", "HA"),
    ("CA", "HA2"),
    ("CA", "HA3"),
)


def _is_protein_hydrogen(atom: AtomRecord) -> bool:
    elem = atom.element.strip().upper()
    if elem:
        return elem in ("H", "D")
    if atom.record_type == "ATOM":
        return atom.name.startswith("H")
    return atom.resname.upper() in ("HOH", "WAT", "DOD") and atom.name.startswith(("H", "D"))


def check_all_finite_coords(struct: ParsedStructure) -> list[str]:
    bad: list[str] = []
    for rec in struct.atoms + struct.hetatms:
        if not np.all(np.isfinite(rec.coords)):
            bad.append(f"{rec.record_type} {rec.chain} {rec.resseq}{rec.icode.strip()} {rec.resname} {rec.name}")
    return bad


def check_steric_clashes(
    struct: ParsedStructure,
    cutoff: float = 1.2,
    include_hetatm: bool = True,
) -> list[tuple[str, str, float]]:
    coords_list: list[np.ndarray] = []
    meta_list: list[tuple[int, int, str, str, str]] = []
    # meta: (res_idx, chain_seg, atom_name, resname, label)

    for res_idx, res in enumerate(struct.residues):
        for aname, arec in res.atom_records.items():
            if _is_protein_hydrogen(arec):
                continue
            coords_list.append(arec.coords)
            lbl = f"{res.chain}:{res.resname}{res.resseq}{res.icode.strip()}.{aname}"
            meta_list.append((res_idx, res.chain_segment, aname, res.resname, lbl))

    if include_hetatm:
        for het_idx, hrec in enumerate(struct.hetatms):
            if _is_protein_hydrogen(hrec):
                continue
            coords_list.append(hrec.coords)
            lbl = f"HETATM:{hrec.chain}:{hrec.resname}{hrec.resseq}.{hrec.name}"
            meta_list.append((-1 - het_idx, -1, hrec.name, hrec.resname, lbl))

    if len(coords_list) < 2:
        return []

    coords = np.vstack(coords_list)
    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=cutoff)
    clashes: list[tuple[str, str, float]] = []

    for i, j in sorted(pairs):
        ri, si, ai, rni, li = meta_list[i]
        rj, sj, aj, rnj, lj = meta_list[j]
        if ri < 0 and rj < 0:
            continue
        if ri >= 0 and ri == rj:
            continue
        dist = float(np.linalg.norm(coords[i] - coords[j]))
        if dist >= cutoff:
            continue
        if ri >= 0 and rj >= 0:
            if (
                si == sj
                and struct.residues[ri].chain == struct.residues[rj].chain
                and abs(ri - rj) == 1
                and (ai in _BACKBONE_HEAVY or aj in _BACKBONE_HEAVY)
            ):
                ca_i = struct.residues[ri].atoms.get("CA")
                ca_j = struct.residues[rj].atoms.get("CA")
                if ca_i is not None and ca_j is not None and float(np.linalg.norm(ca_i - ca_j)) <= 4.5:
                    continue
        clashes.append((li, lj, dist))
    return clashes


def _moller_trumbore_segment(
    p0: np.ndarray,
    p1: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    eps: float = 1e-8,
) -> bool:
    d = p1 - p0
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(d, e2)
    a = float(np.dot(e1, h))
    if abs(a) < eps:
        return False
    f = 1.0 / a
    s = p0 - v0
    u = f * float(np.dot(s, h))
    if u < -1e-6 or u > 1.0 + 1e-6:
        return False
    q = np.cross(s, e1)
    v = f * float(np.dot(d, q))
    if v < -1e-6 or (u + v) > 1.0 + 1e-6:
        return False
    t = f * float(np.dot(e2, q))
    return 1e-5 < t < (1.0 - 1e-5)


def check_ring_penetrations(struct: ParsedStructure) -> list[tuple[str, str, str]]:
    residues = struct.residues
    if not residues:
        return []

    # Collect all covalent bonds as (res_a, atom_a, p_a, res_b, atom_b, p_b)
    bonds: list[tuple[int, str, np.ndarray, int, str, np.ndarray]] = []
    for r_idx, res in enumerate(residues):
        rn = res.resname
        atom_pairs = (
            _BACKBONE_HEAVY_BONDS
            + _SIDECHAIN_HEAVY_BONDS.get(rn, ())
            + _BACKBONE_H_BONDS
            + _COMMON_H_BONDS.get(rn, ())
        )
        for a1, a2 in atom_pairs:
            p1 = res.atoms.get(a1)
            p2 = res.atoms.get(a2)
            if p1 is not None and p2 is not None:
                bonds.append((r_idx, a1, p1, r_idx, a2, p2))

        if r_idx + 1 < len(residues):
            nxt = residues[r_idx + 1]
            if res.chain_segment == nxt.chain_segment and res.chain == nxt.chain:
                ca1 = res.atoms.get("CA")
                ca2 = nxt.atoms.get("CA")
                c1 = res.atoms.get("C")
                n2 = nxt.atoms.get("N")
                if (
                    ca1 is not None
                    and ca2 is not None
                    and c1 is not None
                    and n2 is not None
                    and float(np.linalg.norm(ca1 - ca2)) <= 4.5
                ):
                    bonds.append((r_idx, "C", c1, r_idx + 1, "N", n2))

    if not bonds:
        return []

    bond_mids = np.array([0.5 * (b[2] + b[5]) for b in bonds], dtype=np.float64)
    bond_tree = cKDTree(bond_mids)

    penetrations: list[tuple[str, str, str]] = []
    for r_idx, res in enumerate(residues):
        ring_defs = _RING_VERTICES.get(res.resname)
        if not ring_defs:
            continue
        for ring_tag, ring_atoms in ring_defs:
            verts: list[np.ndarray] = []
            missing = False
            for aname in ring_atoms:
                pt = res.atoms.get(aname)
                if pt is None:
                    missing = True
                    break
                verts.append(pt)
            if missing:
                continue
            v_arr = np.vstack(verts)
            centroid = np.mean(v_arr, axis=0)
            radius = float(np.max(np.linalg.norm(v_arr - centroid, axis=1)))
            cand_indices = bond_tree.query_ball_point(centroid, r=radius + 3.0)
            m = len(verts)
            ring_atom_set = set(ring_atoms)

            for b_idx in cand_indices:
                ra, aa, pa, rb, ab, pb = bonds[b_idx]
                if ra == r_idx and aa in ring_atom_set:
                    continue
                if rb == r_idx and ab in ring_atom_set:
                    continue
                if ra == r_idx and rb == r_idx:
                    continue
                hit = False
                for k in range(m):
                    if _moller_trumbore_segment(pa, pb, centroid, verts[k], verts[(k + 1) % m]):
                        hit = True
                        break
                if hit:
                    ring_desc = f"{res.chain}:{res.resname}{res.resseq}({ring_tag})"
                    ra_res = residues[ra]
                    rb_res = residues[rb]
                    if ra == rb:
                        bond_res_desc = f"{ra_res.chain}:{ra_res.resname}{ra_res.resseq}"
                    else:
                        bond_res_desc = (
                            f"{ra_res.chain}:{ra_res.resname}{ra_res.resseq}-"
                            f"{rb_res.chain}:{rb_res.resname}{rb_res.resseq}"
                        )
                    penetrations.append((ring_desc, bond_res_desc, f"{aa}-{ab}"))
    return penetrations


def check_chirality(struct: ParsedStructure) -> list[tuple[str, str, float]]:
    errors: list[tuple[str, str, float]] = []
    for res in struct.residues:
        a = res.atoms
        desc = f"{res.chain}:{res.resname}{res.resseq}{res.icode.strip()}"
        if res.resname != "GLY" and all(k in a for k in ("N", "CA", "C", "CB")):
            vol = float(np.dot(a["CB"] - a["CA"], np.cross(a["N"] - a["CA"], a["C"] - a["CA"])))
            if vol <= 0.0:
                errors.append((desc, "CA(L)", vol))
        if res.resname == "ILE" and all(k in a for k in ("CA", "CB", "CG1", "CG2")):
            vol = float(np.dot(a["CG2"] - a["CB"], np.cross(a["CA"] - a["CB"], a["CG1"] - a["CB"])))
            if vol <= 0.0:
                errors.append((desc, "ILE_CB(S)", vol))
        if res.resname == "THR" and all(k in a for k in ("CA", "CB", "OG1", "CG2")):
            vol = float(np.dot(a["CG2"] - a["CB"], np.cross(a["OG1"] - a["CB"], a["CA"] - a["CB"])))
            if vol >= 0.0:
                errors.append((desc, "THR_CB(R)", vol))
    return errors


def check_peptide_bonds(
    struct: ParsedStructure,
    min_len: float = 1.25,
    max_len: float = 1.45,
    max_outlier_fraction: float = 0.0,
    hard_min: float = 0.90,
    hard_max: float = 1.60,
) -> list[str]:
    residues = struct.residues
    issues: list[str] = []
    lengths: list[float] = []
    outliers: list[tuple[int, float]] = []

    for i in range(len(residues) - 1):
        r1 = residues[i]
        r2 = residues[i + 1]
        if r1.chain_segment != r2.chain_segment or r1.chain != r2.chain:
            continue
        ca1 = r1.atoms.get("CA")
        ca2 = r2.atoms.get("CA")
        if ca1 is None or ca2 is None:
            continue
        if float(np.linalg.norm(ca1 - ca2)) > 4.5:
            continue
        c1 = r1.atoms.get("C")
        n2 = r2.atoms.get("N")
        if c1 is None or n2 is None:
            issues.append(f"Missing C/N between {r1.chain}:{r1.resseq} and {r2.chain}:{r2.resseq}")
            continue
        d = float(np.linalg.norm(c1 - n2))
        lengths.append(d)
        if not (hard_min <= d <= hard_max):
            issues.append(f"Extreme C-N bond {r1.resseq}-{r2.resseq}: {d:.3f} A")
        if not (min_len <= d <= max_len):
            outliers.append((r1.resseq, d))

    if lengths:
        frac = len(outliers) / len(lengths)
        if frac > max_outlier_fraction:
            issues.append(
                f"Peptide bond outlier fraction {frac:.3f} > {max_outlier_fraction:.3f} "
                f"({len(outliers)}/{len(lengths)}: {outliers[:5]})"
            )
    return issues


def assert_physical_invariants(
    struct: ParsedStructure,
    *,
    include_hetatm: bool = True,
    max_peptide_outlier_fraction: float = 0.0,
) -> None:
    finite_bad = check_all_finite_coords(struct)
    assert finite_bad == [], f"Non-finite coordinates: {finite_bad[:5]}"
    clashes = check_steric_clashes(struct, include_hetatm=include_hetatm)
    assert clashes == [], f"Steric clashes found ({len(clashes)}): {clashes[:5]}"
    pens = check_ring_penetrations(struct)
    assert pens == [], f"Ring penetrations found ({len(pens)}): {pens[:5]}"
    chiral = check_chirality(struct)
    assert chiral == [], f"Chirality errors found ({len(chiral)}): {chiral[:5]}"
    pep = check_peptide_bonds(struct, max_outlier_fraction=max_peptide_outlier_fraction)
    assert pep == [], f"Peptide bond violations: {pep}"


# ---------------------------------------------------------------------------
# Subprocess, Synthetic Structure, Checkpoint & OpenMM Mock Helpers
# ---------------------------------------------------------------------------

def run_cli(args: list[str], cwd: Path, timeout: float = 180.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "cgback.backmapper_app", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _run_uv_build(uv_bin: str, args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(
        [uv_bin, "build", "--offline", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if res.returncode != 0:
        combined = f"{res.stdout}\n{res.stderr}".lower()
        if any(tok in combined for tok in ("offline", "cache", "no solution", "failed to fetch")):
            res = subprocess.run(
                [uv_bin, "build", *args],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=120,
            )
    return res


def _pdb_line(
    serial: int,
    atom_name: str,
    resname: str,
    chain: str,
    resseq: int,
    xyz: tuple[float, float, float] | np.ndarray,
    *,
    record: str = "ATOM",
    altloc: str = " ",
    icode: str = " ",
    occ: float = 1.0,
    bfac: float = 0.0,
    element: str | None = None,
) -> str:
    an = f" {atom_name:<3s}" if len(atom_name) < 4 else f"{atom_name:<4s}"
    el = element if element is not None else atom_name[0]
    s_str = f"{serial % 100000:5d}"
    return (
        f"{record:<6s}{s_str} {an}{altloc}{resname:>3s} {chain}{resseq:4d}{icode}   "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{occ:6.2f}{bfac:6.2f}          {el:>2s}"
    )


def make_helix_ca_pdb(
    residues: list[str],
    *,
    chain: str = "A",
    start_resnum: int = 1,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> str:
    lines: list[str] = []
    ox, oy, oz = offset
    for idx, resname in enumerate(residues):
        x = ox + 2.3 * math.cos(idx * 1.745)
        y = oy + 2.3 * math.sin(idx * 1.745)
        z = oz + 1.5 * idx
        lines.append(_pdb_line(idx + 1, "CA", resname, chain, start_resnum + idx, (x, y, z), element="C"))
    lines.append("TER")
    lines.append("END")
    return "\n".join(lines) + "\n"


def _make_phe_residue_lines(
    start_serial: int,
    chain: str,
    resseq: int,
) -> list[str]:
    atoms = [
        ("N", (-3.50, 1.20, 0.50), "N"),
        ("CA", (-3.00, 0.00, 0.00), "C"),
        ("C", (-3.50, -1.20, 0.50), "C"),
        ("O", (-4.70, -1.20, 0.50), "O"),
        ("CB", (-1.80, 0.00, 0.00), "C"),
        ("CG", (1.39, 0.00, 0.00), "C"),
        ("CD1", (0.70, 1.20, 0.00), "C"),
        ("CE1", (-0.70, 1.20, 0.00), "C"),
        ("CZ", (-1.39, 0.00, 0.00), "C"),
        ("CE2", (-0.70, -1.20, 0.00), "C"),
        ("CD2", (0.70, -1.20, 0.00), "C"),
    ]
    return [
        _pdb_line(start_serial + i, name, "PHE", chain, resseq, xyz, element=el)
        for i, (name, xyz, el) in enumerate(atoms)
    ]


def _make_l_backbone(
    ca: np.ndarray,
    n_vec: np.ndarray,
    c_vec: np.ndarray,
) -> dict[str, np.ndarray]:
    n_pos = ca + 1.46 * (n_vec / np.linalg.norm(n_vec))
    c_pos = ca + 1.52 * (c_vec / np.linalg.norm(c_vec))
    v_n = n_pos - ca
    v_c = c_pos - ca
    o_dir = v_c - 0.5 * v_n
    o_pos = c_pos + 1.23 * (o_dir / np.linalg.norm(o_dir))
    cb_dir = np.cross(v_n, v_c) - 0.4 * (v_n + v_c)
    cb_pos = ca + 1.53 * (cb_dir / np.linalg.norm(cb_dir))
    return {"N": n_pos, "CA": ca, "C": c_pos, "O": o_pos, "CB": cb_pos}


def _make_l_backbone_from_cb(
    ca: np.ndarray,
    cb: np.ndarray,
    c_hint: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    ca = np.asarray(ca, dtype=np.float64)
    cb = np.asarray(cb, dtype=np.float64)
    u_cb = (cb - ca) / np.linalg.norm(cb - ca)
    ref = np.asarray(c_hint, dtype=np.float64) if c_hint is not None else np.array([1.0, 0.0, 0.0])
    ref_norm = float(np.linalg.norm(ref))
    if ref_norm < 1e-6 or abs(float(np.dot(ref / ref_norm, u_cb))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0]) if abs(float(u_cb[1])) < 0.9 else np.array([0.0, 0.0, 1.0])
    p = ref - float(np.dot(ref, u_cb)) * u_cb
    e_c = p / np.linalg.norm(p)
    e_perp = np.cross(u_cb, e_c)
    ang = math.radians(115.0)
    u_c = 0.94 * e_c - 0.34 * u_cb
    u_c /= np.linalg.norm(u_c)
    u_n = 0.94 * (math.cos(ang) * e_c - math.sin(ang) * e_perp) - 0.34 * u_cb
    u_n /= np.linalg.norm(u_n)
    n_pos = ca + 1.46 * u_n
    c_pos = ca + 1.52 * u_c
    o_dir = (c_pos - ca) - 0.5 * (n_pos - ca)
    o_pos = c_pos + 1.23 * (o_dir / np.linalg.norm(o_dir))
    return {"N": n_pos, "CA": ca, "C": c_pos, "O": o_pos, "CB": cb}


def make_ring_penetration_pdb(kind: str) -> str:
    """Build all-atom PDB with PHE A 1 ring at z=0 pierced by GLN, GLU, or PEPTIDE."""
    lines = _make_phe_residue_lines(1, "A", 1)
    lines.append("TER")
    s = len(lines) + 1
    if kind in ("GLN", "GLU"):
        ca = np.array([1.20, 3.20, -2.50])
        bb = _make_l_backbone(ca, np.array([1.0, 0.2, 0.0]), np.array([0.0, 1.0, 0.3]))
        atoms = [
            ("N", bb["N"], "N"),
            ("CA", bb["CA"], "C"),
            ("C", bb["C"], "C"),
            ("O", bb["O"], "O"),
            ("CB", (0.20, 2.40, -2.00), "C"),
            ("CG", (0.00, 1.20, -1.50), "C"),
            ("CD", (0.00, 0.00, -0.70), "C"),
            ("OE1", (1.10, 0.00, -1.20), "O"),
            ("NE2" if kind == "GLN" else "OE2", (0.00, 0.00, 0.70), "N" if kind == "GLN" else "O"),
        ]
        for aname, xyz, el in atoms:
            lines.append(_pdb_line(s, aname, kind, "B", 1, xyz, element=el))
            s += 1
        lines.append("TER")
    elif kind == "PEPTIDE":
        # ALA B 1 (C at (0,0,-0.66)) bonded to ALA B 2 (N at (0,0,+0.67)) piercing PHE A 1 at (0,0,0)
        ca1 = np.array([0.00, 1.20, -1.50])
        n1 = np.array([1.10, 1.80, -2.20])
        c1 = np.array([0.00, 0.00, -0.66])
        v_n1 = n1 - ca1
        v_c1 = c1 - ca1
        cb1_dir = np.cross(v_n1, v_c1) - 0.4 * (v_n1 + v_c1)
        cb1 = ca1 + 1.53 * (cb1_dir / np.linalg.norm(cb1_dir))
        r1 = [
            ("N", n1, "N"),
            ("CA", ca1, "C"),
            ("C", c1, "C"),
            ("O", (0.85, 0.00, -1.55), "O"),
            ("CB", cb1, "C"),
        ]
        ca2 = np.array([0.00, -1.20, 1.50])
        n2 = np.array([0.00, 0.00, 0.67])
        c2 = np.array([-1.10, -1.80, 2.20])
        v_n2 = n2 - ca2
        v_c2 = c2 - ca2
        cb2_dir = np.cross(v_n2, v_c2) - 0.4 * (v_n2 + v_c2)
        cb2 = ca2 + 1.53 * (cb2_dir / np.linalg.norm(cb2_dir))
        r2 = [
            ("N", n2, "N"),
            ("CA", ca2, "C"),
            ("C", c2, "C"),
            ("O", (-1.10, -1.80, 3.43), "O"),
            ("CB", cb2, "C"),
        ]
        for aname, xyz, el in r1:
            lines.append(_pdb_line(s, aname, "ALA", "B", 1, xyz, element=el))
            s += 1
        for aname, xyz, el in r2:
            lines.append(_pdb_line(s, aname, "ALA", "B", 2, xyz, element=el))
            s += 1
        lines.append("TER")
    else:
        raise ValueError(f"Unknown kind: {kind}")
    lines.append("END")
    return "\n".join(lines) + "\n"


def make_disulfide_cys_pdb(resname: str = "CYS") -> str:
    """Build 2-chain PDB with disulfide bridge (SG-SG = 2.03 A) and isolated reduced CYS."""
    lines: list[str] = []
    s = 1
    # Chain A: res 1 (SG at 0,0,0) -> res 2 (linker) -> res 3 (SG at 2.03,0,0)
    ca1 = np.array([-2.2, 2.2, 0.0])
    cb1 = np.array([-1.5, 0.8, 0.0])
    bb1 = _make_l_backbone_from_cb(ca1, cb1, c_hint=np.array([1.0, 1.0, 0.0]))
    r1 = [("N", bb1["N"], "N"), ("CA", ca1, "C"), ("C", bb1["C"], "C"), ("O", bb1["O"], "O"), ("CB", cb1, "C"), ("SG", (0.0, 0.0, 0.0), "S")]

    ca2 = np.array([0.8, 4.4, 0.0])
    bb2 = _make_l_backbone(ca2, np.array([-1.0, -0.5, 0.0]), np.array([1.0, -0.5, 0.0]))
    r2 = [("N", bb2["N"], "N"), ("CA", ca2, "C"), ("C", bb2["C"], "C"), ("O", bb2["O"], "O"), ("CB", bb2["CB"], "C")]

    ca3 = np.array([4.23, 2.2, 0.0])
    cb3 = np.array([3.53, 0.8, 0.0])
    bb3 = _make_l_backbone_from_cb(ca3, cb3, c_hint=np.array([1.0, 0.2, 0.0]))
    r3 = [("N", bb3["N"], "N"), ("CA", ca3, "C"), ("C", bb3["C"], "C"), ("O", bb3["O"], "O"), ("CB", cb3, "C"), ("SG", (2.03, 0.0, 0.0), "S")]

    for aname, xyz, el in r1:
        lines.append(_pdb_line(s, aname, resname, "A", 1, xyz, element=el))
        s += 1
    for aname, xyz, el in r2:
        lines.append(_pdb_line(s, aname, "ALA", "A", 2, xyz, element=el))
        s += 1
    for aname, xyz, el in r3:
        lines.append(_pdb_line(s, aname, resname, "A", 3, xyz, element=el))
        s += 1
    lines.append("TER")

    # Chain B: isolated reduced CYS B 1 far away (x = 18.0)
    ca_b = np.array([18.0, 0.0, 0.0])
    cb_b = np.array([18.0, -1.5, 0.0])
    bb_b = _make_l_backbone_from_cb(ca_b, cb_b)
    rb = [("N", bb_b["N"], "N"), ("CA", ca_b, "C"), ("C", bb_b["C"], "C"), ("O", bb_b["O"], "O"), ("CB", cb_b, "C"), ("SG", (19.5, -2.0, 0.0), "S")]
    for aname, xyz, el in rb:
        lines.append(_pdb_line(s, aname, "CYS", "B", 1, xyz, element=el))
        s += 1
    lines.append("TER")
    lines.append("END")
    return "\n".join(lines) + "\n"


def _find_checkpoint_file(pattern: str) -> Path:
    ckpt_dir = REPO_ROOT / "src" / "cgback" / "checkpoints"
    matches = sorted(ckpt_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"Checkpoint matching {pattern} not found in {ckpt_dir}")
    return matches[0]


def _make_legacy_s_checkpoint(dst: Path) -> Path:
    s_ckpt = _find_checkpoint_file("*layers-002*.pt")
    try:
        data = torch.load(s_ckpt, map_location="cpu", weights_only=True)
    except Exception:
        data = torch.load(s_ckpt, map_location="cpu", weights_only=False)
    payload = dict(data) if isinstance(data, dict) else {"model": data}
    payload["legacy_meta"] = argparse.Namespace(tag="legacy-v1.0")
    torch.save(payload, dst)
    return dst


@contextlib.contextmanager
def _mock_openmm(
    monkeypatch: pytest.MonkeyPatch,
    *,
    raise_on_context: bool = False,
) -> Iterator[dict[str, Any]]:
    tracker: dict[str, Any] = {
        "topology_created": False,
        "chains_added": 0,
        "residues_added": 0,
        "atoms_added": 0,
        "pdbx_called": False,
        "minimized_called": False,
    }

    openmm_mod = types.ModuleType("openmm")
    openmm_app = types.ModuleType("openmm.app")
    openmm_openmm = types.ModuleType("openmm.openmm")
    openmm_unit = types.ModuleType("openmm.unit")

    class OpenMMException(Exception):
        pass

    class Vec3:
        def __init__(self, x: float, y: float, z: float) -> None:
            self.x = x
            self.y = y
            self.z = z

    class _FakeElement:
        def __init__(self, sym: str) -> None:
            self.symbol = sym

        @classmethod
        def getBySymbol(cls, sym: str) -> _FakeElement:
            return cls(sym)

    class _FakeAtom:
        def __init__(self, index: int, name: str, element: Any) -> None:
            self.index = index
            self.name = name
            self.element = element

    class _FakeResidue:
        def __init__(self, name: str, id_str: str) -> None:
            self.name = name
            self.id = id_str
            self._atoms: list[_FakeAtom] = []

        def atoms(self) -> list[_FakeAtom]:
            return list(self._atoms)

    class _FakeChain:
        def __init__(self, id_str: str) -> None:
            self.id = id_str
            self._residues: list[_FakeResidue] = []

    class Topology:
        def __init__(self) -> None:
            tracker["topology_created"] = True
            self._chains: list[_FakeChain] = []
            self._residues: list[_FakeResidue] = []
            self._atoms: list[_FakeAtom] = []

        def addChain(self, id: str = "") -> _FakeChain:
            tracker["chains_added"] += 1
            c = _FakeChain(id)
            self._chains.append(c)
            return c

        def addResidue(self, name: str, chain: _FakeChain, id: str = "", insertionCode: str = "") -> _FakeResidue:
            tracker["residues_added"] += 1
            r = _FakeResidue(name, id)
            chain._residues.append(r)
            self._residues.append(r)
            return r

        def addAtom(self, name: str, element: Any, residue: _FakeResidue) -> _FakeAtom:
            tracker["atoms_added"] += 1
            a = _FakeAtom(len(self._atoms), name, element)
            residue._atoms.append(a)
            self._atoms.append(a)
            return a

        def addBond(self, atom1: _FakeAtom, atom2: _FakeAtom) -> None:
            return None

        def createStandardBonds(self) -> None:
            return None

        def atoms(self) -> list[_FakeAtom]:
            return list(self._atoms)

        def residues(self) -> list[_FakeResidue]:
            return list(self._residues)

        def chains(self) -> list[_FakeChain]:
            return list(self._chains)

    class PDBxFile:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            tracker["pdbx_called"] = True
            raise AssertionError("PDBxFile disk round-trip should not be used in v1.2.0")

    class _FakeSystem:
        def setParticleMass(self, idx: int, mass: Any) -> None:
            return None

    class ForceField:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            return None

        def createSystem(self, *args: Any, **kwargs: Any) -> _FakeSystem:
            return _FakeSystem()

        def registerResidueTemplates(self, *args: Any, **kwargs: Any) -> None:
            return None

    class _FakePlatform:
        def __init__(self, name: str) -> None:
            self._name = name

        def getName(self) -> str:
            return self._name

    class Platform:
        @staticmethod
        def getNumPlatforms() -> int:
            return 1

        @staticmethod
        def getPlatform(i: int) -> _FakePlatform:
            return _FakePlatform("CPU")

        @staticmethod
        def getPlatformByName(name: str) -> _FakePlatform:
            return _FakePlatform(name)

    class VerletIntegrator:
        def __init__(self, dt: Any) -> None:
            return None

    class MinimizationReporter:
        pass

    def _positions_to_array(val: Any) -> np.ndarray:
        if isinstance(val, np.ndarray):
            return val.astype(np.float64)
        if isinstance(val, (list, tuple)) and len(val) > 0 and hasattr(val[0], "x"):
            return np.array([[p.x, p.y, p.z] for p in val], dtype=np.float64)
        if hasattr(val, "x") and hasattr(val, "y") and hasattr(val, "z"):
            return np.array([val.x, val.y, val.z], dtype=np.float64)
        return np.asarray(val, dtype=np.float64)

    class _FakeState:
        def __init__(self, positions: np.ndarray) -> None:
            self._positions = positions

        def getPositions(self, asNumpy: bool = False) -> np.ndarray:
            return self._positions

    class Context:
        def __init__(self, system: Any, integrator: Any, platform: Any) -> None:
            if raise_on_context:
                raise OpenMMException("Mock OpenMM failure")
            self._positions = np.zeros((1, 3), dtype=np.float64)

        def setPositions(self, positions: Any) -> None:
            arr = _positions_to_array(positions)
            self._positions = arr * 0.1  # mock angstroms -> nm

        def getState(self, getPositions: bool = True) -> _FakeState:
            return _FakeState(self._positions)

    class LocalEnergyMinimizer:
        @staticmethod
        def minimize(context: Any, tolerance: Any, max_iterations: int, reporter: Any = None) -> None:
            tracker["minimized_called"] = True

    openmm_mod.OpenMMException = OpenMMException
    openmm_mod.Vec3 = Vec3
    openmm_mod.app = openmm_app
    openmm_mod.openmm = openmm_openmm
    openmm_mod.unit = openmm_unit

    openmm_app.Topology = Topology
    openmm_app.Element = _FakeElement
    openmm_app.PDBxFile = PDBxFile
    openmm_app.ForceField = ForceField
    openmm_app.CutoffNonPeriodic = "CutoffNonPeriodic"
    openmm_app.element = types.SimpleNamespace(
        hydrogen=_FakeElement("H"),
        carbon=_FakeElement("C"),
        nitrogen=_FakeElement("N"),
        oxygen=_FakeElement("O"),
        sulfur=_FakeElement("S"),
        get_by_symbol=lambda sym: _FakeElement(sym),
    )

    openmm_openmm.Context = Context
    openmm_openmm.LocalEnergyMinimizer = LocalEnergyMinimizer
    openmm_openmm.MinimizationReporter = MinimizationReporter
    openmm_openmm.Platform = Platform
    openmm_openmm.VerletIntegrator = VerletIntegrator

    openmm_unit.angstroms = 0.1
    openmm_unit.angstrom = 0.1
    openmm_unit.nanometers = 1.0
    openmm_unit.nanometer = 1.0
    openmm_unit.dalton = 1.0
    openmm_unit.kilojoules_per_mole = 1.0
    openmm_unit.femtoseconds = 1.0
    openmm_unit.Quantity = lambda val, unit: _positions_to_array(val) * unit

    monkeypatch.setitem(sys.modules, "openmm", openmm_mod)
    monkeypatch.setitem(sys.modules, "openmm.app", openmm_app)
    monkeypatch.setitem(sys.modules, "openmm.openmm", openmm_openmm)
    monkeypatch.setitem(sys.modules, "openmm.unit", openmm_unit)
    # Force reload if cgback.minimization was previously imported without mock
    sys.modules.pop("cgback.minimization", None)
    yield tracker
    sys.modules.pop("cgback.minimization", None)


# ===========================================================================
# TIER 1: Feature Coverage (36 tests — 6 per feature F1-F6)
# ===========================================================================

# --- F1: CLI Interface, Flags & Error Handling ---

def test_T1_F1_01_cli_version_and_help(tmp_path: Path) -> None:
    res_ver = run_cli(["--version"], cwd=tmp_path)
    assert res_ver.returncode == 0
    assert "1.2.0" in res_ver.stdout

    res_help = run_cli(["--help"], cwd=tmp_path)
    assert res_help.returncode == 0
    help_text = res_help.stdout
    for flag in (
        "--output",
        "--model",
        "--num-timesteps",
        "--device",
        "--batch",
        "--seed",
        "--keep",
        "--energy-minimization",
        "--ignore-existing",
        "--verbose",
        "--fix-structure-model",
        "--fix-structure-max-iterations",
        "--skip-sampling",
        "--skip-add-hydrogen",
        "--skip-fix-structure",
        "--skip-fix-structure-clashes",
    ):
        assert flag in help_text, f"Missing expected flag {flag} in --help"

    # Also verify installed console script entry point when present in venv/PATH
    cgback_bin = shutil.which("cgback") or str(Path(sys.executable).with_name("cgback"))
    if Path(cgback_bin).exists():
        script_ver = subprocess.run([cgback_bin, "--version"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
        assert script_ver.returncode == 0
        assert "1.2.0" in script_ver.stdout


def test_T1_F1_02_excluded_flags_absent_from_help_and_rejected(tmp_path: Path) -> None:
    res_help = run_cli(["--help"], cwd=tmp_path)
    assert res_help.returncode == 0
    help_lower = res_help.stdout.lower()
    for excluded in (
        "--diffuser",
        "--precision",
        "torch.compile",
        "--torch-compile",
        "--report",
        "best-of-k",
        "restraints",
        "force-field",
        "--pbc",
        "stream",
    ):
        assert excluded not in help_lower, f"Excluded flag/feature '{excluded}' appeared in --help"

    bad_invocations = [
        ["--diffuser", "DDPM"],
        ["--diffuser", "DDIM"],
        ["--precision", "fp16"],
        ["--torch-compile"],
        ["--report", "report.json"],
        ["--all-models"],
        ["--stream-models"],
        ["--best-of-k", "4"],
        ["--restraints"],
        ["--force-field", "amber14"],
        ["--pbc"],
    ]
    out_pdb = tmp_path / "out.pdb"
    inp = str(DATA_DIR / "cg_2lcn.pdb")
    for extra in bad_invocations:
        res = run_cli([inp, "-o", str(out_pdb), *extra], cwd=tmp_path)
        assert res.returncode == 2, f"Expected argparse exit 2 for {extra}, got {res.returncode}: {res.stderr}"
    assert not out_pdb.exists()


def test_T1_F1_03_cli_models_S_M_L_and_seed_determinism(tmp_path: Path) -> None:
    inp = str(DATA_DIR / "cg_2lcn.pdb")
    outputs: dict[str, Path] = {}
    for m in ("S", "M", "L"):
        out_p = tmp_path / f"out_{m}.pdb"
        res = run_cli([inp, "-o", str(out_p), "-m", m, "-s", "123", "-d", "cpu"], cwd=tmp_path)
        assert res.returncode == 0, res.stderr
        parsed = parse_pdb(out_p)
        assert len(parsed.residues) == 19
        assert all(len(r.atoms) >= 7 for r in parsed.residues)
        outputs[m] = out_p

    out_s2 = tmp_path / "out_S_repeat.pdb"
    res2 = run_cli([inp, "-o", str(out_s2), "-m", "S", "-s", "123", "-d", "cpu"], cwd=tmp_path)
    assert res2.returncode == 0, res2.stderr
    assert outputs["S"].read_bytes() == out_s2.read_bytes()


def test_T1_F1_04_cli_upfront_output_extension_validation(tmp_path: Path) -> None:
    bad_out = tmp_path / "out.xyz"
    res = run_cli([str(DATA_DIR / "cg_2lcn.pdb"), "-o", str(bad_out), "-m", "S", "-d", "cpu"], cwd=tmp_path)
    assert res.returncode == 1
    assert not bad_out.exists()
    combined = (res.stdout + res.stderr).lower()
    assert any(tok in combined for tok in ("format", "extension", "unsupported", ".xyz", "pdb", "cif"))


def test_T1_F1_05_cli_custom_model_missing_required_flags_fails_loudly(tmp_path: Path) -> None:
    out_p = tmp_path / "out.pdb"
    res1 = run_cli([str(DATA_DIR / "cg_2lcn.pdb"), "-m", "C", "-o", str(out_p)], cwd=tmp_path)
    assert res1.returncode == 1
    assert not out_p.exists()

    s_ckpt = _find_checkpoint_file("*layers-002*.pt")
    res2 = run_cli(
        [str(DATA_DIR / "cg_2lcn.pdb"), "-m", "C", "--custom-model-checkpoint-path", str(s_ckpt), "-o", str(out_p)],
        cwd=tmp_path,
    )
    assert res2.returncode == 1
    combined = (res2.stdout + res2.stderr).lower()
    assert any(tok in combined for tok in ("custom", "missing", "required", "num-timesteps", "num_timesteps"))


def test_T1_F1_06_cli_keep_intermediates_before_extension(tmp_path: Path) -> None:
    inp = str(DATA_DIR / "cg_2lcn.pdb")
    for ext in ("pdb", "cif"):
        out_p = tmp_path / f"sample_out.{ext}"
        res = run_cli([inp, "-o", str(out_p), "-m", "S", "-k", "-d", "cpu"], cwd=tmp_path)
        assert res.returncode == 0, res.stderr
        assert out_p.exists()
        assert (tmp_path / f"sample_out_#1-SAMPLING.{ext}").exists()
        assert list(tmp_path.glob(f"sample_out_#2-*.{ext}")), f"Missing #2 intermediate for .{ext}"
        assert list(tmp_path.glob(f"sample_out_#3-*.{ext}")), f"Missing #3 intermediate for .{ext}"
        assert not list(tmp_path.glob(f"sample_out.{ext}_#*"))


# --- F2: Python Library API & Reusable Backmapper ---

def test_T1_F2_01_public_api_exports_and_version() -> None:
    import cgback
    from cgback import (
        Backmapper,
        CGBackError,
        System,
        __version__,
        backmap,
        load,
        write,
    )

    assert __version__ == "1.2.0"
    assert cgback.__version__ == "1.2.0"
    assert issubclass(CGBackError, Exception)
    for obj in (Backmapper, System, load, backmap, write):
        assert obj is not None


def test_T1_F2_02_convenience_load_backmap_write_roundtrip(tmp_path: Path) -> None:
    import cgback

    sys_in = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    assert isinstance(sys_in, cgback.System)
    mask_before = sys_in.heavy_mask.copy()

    sys_out = cgback.backmap(sys_in, model="S", device="cpu", seed=42)
    assert isinstance(sys_out, cgback.System)
    assert np.array_equal(sys_in.heavy_mask, mask_before)

    out_path = tmp_path / "api_out.pdb"
    cgback.write(sys_out, out_path)
    parsed = parse_pdb(out_path)
    assert len(parsed.residues) == 19
    assert_physical_invariants(parsed, max_peptide_outlier_fraction=0.20)


def test_T1_F2_03_reusable_backmapper_multiple_structures() -> None:
    import cgback

    bm = cgback.Backmapper(model="S", device="cpu", fix_structure_model="S")
    if hasattr(bm, "model") and bm.model is not None:
        assert not bm.model.training
    assert getattr(bm, "checkpoint", None) is None

    s_2lcn = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    s_part = cgback.load(DATA_DIR / "cg_partial.pdb")
    part_heavy_before = s_part.heavy_coordinates[0].copy()

    res1 = bm.backmap(s_2lcn, seed=42)
    res2 = bm.backmap(s_part, seed=42)
    res1_again = bm.backmap(s_2lcn, seed=42)

    assert np.allclose(res1.heavy_coordinates, res1_again.heavy_coordinates, atol=1e-6, equal_nan=True)
    assert len(res2.residue_types) == 3
    assert np.allclose(res2.heavy_coordinates[0], part_heavy_before, atol=1e-5, equal_nan=True)


def test_T1_F2_04_api_raises_typed_exceptions_never_sys_exit(tmp_path: Path) -> None:
    import cgback

    with pytest.raises(cgback.CGBackError):
        cgback.load(tmp_path / "missing.pdb")

    sys_in = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    with pytest.raises(cgback.CGBackError):
        cgback.write(sys_in, tmp_path / "bad.xyz")

    with pytest.raises(cgback.CGBackError):
        cgback.Backmapper(model="C")


def test_T1_F2_05_no_logger_handler_leak_on_repeated_instantiation() -> None:
    import cgback

    loggers = (logging.getLogger("cgback"), logging.getLogger("cgback.backmapper"))
    before = sum(len(lg.handlers) for lg in loggers)
    counts: list[int] = []
    for _ in range(5):
        cgback.Backmapper(model="S", device="cpu")
        counts.append(sum(len(lg.handlers) for lg in loggers))
    assert counts[-1] <= before + 2
    assert len(set(counts[1:])) == 1


def test_T1_F2_06_inplace_false_vs_true_semantics() -> None:
    import cgback

    bm = cgback.Backmapper(model="S", device="cpu", fix_structure_model="S")
    s1 = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    heavy_before = s1.heavy_coordinates.copy()
    mask_before = s1.heavy_mask.copy()

    out1 = bm.backmap(s1, seed=42, inplace=False)
    assert out1 is not s1
    assert np.array_equal(s1.heavy_coordinates, heavy_before, equal_nan=True)
    assert np.array_equal(s1.heavy_mask, mask_before)

    out2 = bm.backmap(s1, seed=42, inplace=True)
    assert out2 is s1
    assert not np.array_equal(s1.heavy_coordinates, heavy_before, equal_nan=True)
    assert np.all(~np.isnan(s1.heavy_coordinates[:, :4, :]))


# --- F3: Metadata-Preserving PDB/mmCIF I/O ---

def test_T1_F3_01_preserve_chain_ids_resnums_cryst1_pdb(tmp_path: Path) -> None:
    import cgback

    cryst = "CRYST1   50.000   60.000   70.000  90.00  90.00  90.00 P 1           1"
    resnums = [71, 72, 75, 80]
    resnames = ["ALA", "LEU", "VAL", "SER"]
    lines = [cryst]
    for idx, (rn, rnum) in enumerate(zip(resnames, resnums)):
        x = 2.3 * math.cos(idx * 1.745)
        y = 2.3 * math.sin(idx * 1.745)
        z = 1.5 * idx
        lines.append(_pdb_line(idx + 1, "CA", rn, "P", rnum, (x, y, z), element="C"))
    lines.extend(["TER", "END"])
    inp = tmp_path / "meta.pdb"
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out = tmp_path / "meta_out.pdb"
    cgback.write(cgback.backmap(cgback.load(inp), model="S", seed=42), out)
    parsed = parse_pdb(out)
    assert len(parsed.cryst1) == 1
    assert "50.000" in parsed.cryst1[0] and "70.000" in parsed.cryst1[0]
    assert [r.chain for r in parsed.residues] == ["P", "P", "P", "P"]
    assert [r.resseq for r in parsed.residues] == resnums


def test_T1_F3_02_rcsb_mmcif_group_pdb_atom_and_occupancy(tmp_path: Path) -> None:
    import cgback

    out_cif = tmp_path / "1yiw_out.cif"
    sys_out = cgback.backmap(cgback.load(DATA_DIR / "cg_1yiw.cif"), model="S", seed=42)
    cgback.write(sys_out, out_cif)

    parsed = parse_cif(out_cif)
    assert len(parsed.residues) == 71
    assert all(a.record_type == "ATOM" for a in parsed.atoms)
    assert all(abs(a.occupancy - 1.0) < 1e-4 for a in parsed.atoms)
    assert [r.chain for r in parsed.residues] == ["A"] * 71
    assert [r.resseq for r in parsed.residues] == list(range(1, 72))
    assert_physical_invariants(parsed, max_peptide_outlier_fraction=0.10)


def test_T1_F3_03_hetatm_passthrough_pdb_and_cif(tmp_path: Path) -> None:
    import cgback

    helix = make_helix_ca_pdb(["ALA", "LEU", "GLY", "VAL", "SER", "ALA"], chain="A", start_resnum=1).splitlines()[:-1]
    helix.append(_pdb_line(50, "C1", "LIG", "B", 901, (15.0, 0.0, 0.0), record="HETATM", element="C"))
    helix.append(_pdb_line(51, "O", "HOH", "W", 501, (20.0, 0.0, 0.0), record="HETATM", element="O"))
    helix.append("END")
    inp = tmp_path / "het.pdb"
    inp.write_text("\n".join(helix) + "\n", encoding="utf-8")

    sys_out = cgback.backmap(cgback.load(inp), model="S", seed=42)
    out_pdb = tmp_path / "het_out.pdb"
    out_cif = tmp_path / "het_out.cif"
    cgback.write(sys_out, out_pdb)
    cgback.write(sys_out, out_cif)

    for p, parser_fn in ((out_pdb, parse_pdb), (out_cif, parse_cif)):
        parsed = parser_fn(p)
        assert len(parsed.residues) == 6
        assert len(parsed.hetatms) == 2
        het_keys = {(h.resname, h.chain, h.resseq): h.coords for h in parsed.hetatms}
        assert ("LIG", "B", 901) in het_keys
        assert ("HOH", "W", 501) in het_keys
        assert np.allclose(het_keys[("LIG", "B", 901)], [15.0, 0.0, 0.0], atol=1e-2)
        assert np.allclose(het_keys[("HOH", "W", 501)], [20.0, 0.0, 0.0], atol=1e-2)


def test_T1_F3_04_altloc_selection_default_A_or_blank(tmp_path: Path) -> None:
    import cgback

    lines = [
        _pdb_line(1, "CA", "ALA", "A", 1, (0.0, 0.0, 0.0), altloc="A", element="C"),
        _pdb_line(2, "CA", "ALA", "A", 1, (8.0, 8.0, 8.0), altloc="B", element="C"),
        _pdb_line(3, "CA", "GLY", "A", 2, (3.8, 0.0, 0.0), altloc=" ", element="C"),
        "TER",
        "END",
    ]
    inp = tmp_path / "altloc.pdb"
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out = tmp_path / "altloc_out.pdb"
    cgback.write(cgback.backmap(cgback.load(inp), model="S", seed=42), out)
    parsed = parse_pdb(out)
    assert len(parsed.residues) == 2
    assert np.allclose(parsed.residues[0].atoms["CA"], [0.0, 0.0, 0.0], atol=1e-2)


def test_T1_F3_05_insertion_codes_preserved(tmp_path: Path) -> None:
    import cgback

    spec = [("ALA", 100, " "), ("GLY", 100, "A"), ("SER", 100, "B"), ("LEU", 101, " ")]
    lines = []
    for idx, (rn, rnum, ic) in enumerate(spec):
        x = 2.3 * math.cos(idx * 1.745)
        y = 2.3 * math.sin(idx * 1.745)
        z = 1.5 * idx
        lines.append(_pdb_line(idx + 1, "CA", rn, "A", rnum, (x, y, z), icode=ic, element="C"))
    lines.extend(["TER", "END"])
    inp = tmp_path / "icodes.pdb"
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    sys_out = cgback.backmap(cgback.load(inp), model="S", seed=42)
    out_pdb = tmp_path / "icodes_out.pdb"
    out_cif = tmp_path / "icodes_out.cif"
    cgback.write(sys_out, out_pdb)
    cgback.write(sys_out, out_cif)

    for p, parser_fn in ((out_pdb, parse_pdb), (out_cif, parse_cif)):
        parsed = parser_fn(p)
        assert [(r.resseq, r.icode) for r in parsed.residues] == [(100, " "), (100, "A"), (100, "B"), (101, " ")]


def test_T1_F3_06_residue_and_atom_aliases_cyx_ash_glh_lyn_mse(tmp_path: Path) -> None:
    import cgback

    lines = [
        _pdb_line(1, "CA", "CYX", "A", 1, (2.3, 0.0, 0.0), element="C"),
        _pdb_line(2, "CA", "ASH", "A", 2, (0.0, 2.3, 1.5), element="C"),
        _pdb_line(3, "CA", "GLH", "A", 3, (-2.3, 0.0, 3.0), element="C"),
        _pdb_line(4, "CA", "LYN", "A", 4, (0.0, -2.3, 4.5), element="C"),
        # MSE with SE + backbone aliases HN, OT1, OT2
        _pdb_line(5, "N", "MSE", "A", 5, (1.5, -1.2, 5.2), element="N"),
        _pdb_line(6, "HN", "MSE", "A", 5, (1.0, -1.8, 4.7), element="H"),
        _pdb_line(7, "CA", "MSE", "A", 5, (2.3, 0.0, 6.0), element="C"),
        _pdb_line(8, "C", "MSE", "A", 5, (3.6, 0.3, 6.7), element="C"),
        _pdb_line(9, "OT1", "MSE", "A", 5, (4.6, -0.3, 6.4), element="O"),
        _pdb_line(10, "OT2", "MSE", "A", 5, (3.5, 1.2, 7.6), element="O"),
        _pdb_line(11, "CB", "MSE", "A", 5, (1.5, 1.2, 6.4), element="C"),
        _pdb_line(12, "CG", "MSE", "A", 5, (1.0, 1.3, 7.8), element="C"),
        _pdb_line(13, "SE", "MSE", "A", 5, (0.0, 2.7, 8.2), element="SE"),
        _pdb_line(14, "CE", "MSE", "A", 5, (-0.5, 2.1, 9.8), element="C"),
        "TER",
        "END",
    ]
    inp = tmp_path / "aliases.pdb"
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    sys_out = cgback.backmap(cgback.load(inp), model="S", seed=42, skip_fix_structure=True)
    out = tmp_path / "aliases_out.pdb"
    cgback.write(sys_out, out)
    parsed = parse_pdb(out)
    assert len(parsed.residues) == 5
    mse_res = parsed.residues[4]
    assert mse_res.resname == "MET"
    assert "SD" in mse_res.atoms
    assert np.allclose(mse_res.atoms["SD"], [0.0, 2.7, 8.2], atol=1e-2)
    assert "O" in mse_res.atoms and "OXT" in mse_res.atoms


# --- F4: Structure Fixing & Physical Invariants ---

def test_T1_F4_01_hydrogen_xh_bond_lengths_and_tetrahedral_cx3h1(tmp_path: Path) -> None:
    import cgback

    out = tmp_path / "2lcn_m.pdb"
    cgback.write(cgback.backmap(cgback.load(DATA_DIR / "cg_2lcn.pdb"), model="M", seed=42), out)
    parsed = parse_pdb(out)

    ch_lens: list[float] = []
    nh_lens: list[float] = []
    leu_angles_checked = 0

    for res in parsed.residues:
        for heavy_atom, h_atom in _BACKBONE_H_BONDS + _COMMON_H_BONDS.get(res.resname, ()):
            if h_atom in res.atoms and heavy_atom in res.atoms:
                d = float(np.linalg.norm(res.atoms[h_atom] - res.atoms[heavy_atom]))
                if heavy_atom[0] == "C":
                    ch_lens.append(d)
                    assert 1.05 <= d <= 1.13, f"{res.resname}{res.resseq} {heavy_atom}-{h_atom}={d:.3f}"
                elif heavy_atom[0] == "N":
                    nh_lens.append(d)
                    assert 0.97 <= d <= 1.05, f"{res.resname}{res.resseq} {heavy_atom}-{h_atom}={d:.3f}"
        if res.resname == "LEU" and all(k in res.atoms for k in ("CB", "CG", "CD1", "CD2", "HG")):
            angs: list[float] = []
            for nbr in ("CB", "CD1", "CD2"):
                v1 = res.atoms[nbr] - res.atoms["CG"]
                v2 = res.atoms["HG"] - res.atoms["CG"]
                cos_a = np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0)
                angs.append(float(np.degrees(np.arccos(cos_a))))
            assert all(95.0 <= a <= 125.0 for a in angs), f"Non-tetrahedral LEU CG-HG angles: {angs}"
            assert max(angs) - min(angs) < 12.0, f"Asymmetric LEU CG-HG angles: {angs}"
            leu_angles_checked += 1

    assert len(ch_lens) > 0 and len(nh_lens) > 0
    assert leu_angles_checked == 6


def test_T1_F4_02_asn_gln_amide_hydrogens_consistent(tmp_path: Path) -> None:
    import cgback

    pdb_text = make_helix_ca_pdb(["ALA", "ASN", "LEU", "GLN", "ASN", "GLN"], chain="A", start_resnum=1)
    inp = tmp_path / "amides.pdb"
    inp.write_text(pdb_text, encoding="utf-8")
    out = tmp_path / "amides_out.pdb"
    cgback.write(cgback.backmap(cgback.load(inp), model="M", seed=42), out)
    parsed = parse_pdb(out)

    checked = 0
    for res in parsed.residues:
        if res.resname == "ASN":
            for h in ("HD21", "HD22"):
                assert h in res.atoms
                d = float(np.linalg.norm(res.atoms[h] - res.atoms["ND2"]))
                assert 0.97 <= d <= 1.05
                v1 = res.atoms["CG"] - res.atoms["ND2"]
                v2 = res.atoms[h] - res.atoms["ND2"]
                ang = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0))))
                assert 110.0 <= ang <= 130.0
            checked += 1
        elif res.resname == "GLN":
            for h in ("HE21", "HE22"):
                assert h in res.atoms
                d = float(np.linalg.norm(res.atoms[h] - res.atoms["NE2"]))
                assert 0.97 <= d <= 1.05
                v1 = res.atoms["CD"] - res.atoms["NE2"]
                v2 = res.atoms[h] - res.atoms["NE2"]
                ang = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0))))
                assert 110.0 <= ang <= 130.0
            checked += 1
    assert checked == 4


def test_T1_F4_03_chirality_enforcement_ca_ile_thr(tmp_path: Path) -> None:
    import cgback

    out = tmp_path / "1yiw_chiral.cif"
    cgback.write(cgback.backmap(cgback.load(DATA_DIR / "cg_1yiw.cif"), model="M", seed=42), out)
    parsed = parse_cif(out)
    assert check_chirality(parsed) == []
    assert any(r.resname == "ILE" for r in parsed.residues)
    assert any(r.resname == "THR" for r in parsed.residues)


def test_T1_F4_04_his_protonation_preservation_and_default_hd1(tmp_path: Path) -> None:
    import cgback

    out = tmp_path / "his_out.pdb"
    cgback.write(cgback.backmap(cgback.load(DATA_DIR / "cg_his.pdb"), model="M", seed=42), out)
    parsed = parse_pdb(out)
    assert len(parsed.residues) == 4
    r1, r2, r3, r4 = parsed.residues
    assert "HD1" in r1.atoms and "HE2" not in r1.atoms
    assert "HD1" in r2.atoms and "HE2" not in r2.atoms
    assert "HE2" in r3.atoms and "HD1" not in r3.atoms
    assert "HD1" in r4.atoms and "HE2" in r4.atoms


def test_T1_F4_05_hetatm_steric_clash_obstacle_default(tmp_path: Path) -> None:
    import cgback

    lines = _make_phe_residue_lines(1, "A", 1)
    lines.append("TER")
    # Place HETATM CL 0.4 A away from PHE A 1 CZ=( -1.39, 0, 0 ) while >2.0 A from CA=( -3.0, 0, 0 )
    lines.append(_pdb_line(20, "CL", "CL", "B", 901, (-1.00, 0.00, 0.00), record="HETATM", element="CL"))
    lines.append("END")
    inp = tmp_path / "het_clash.pdb"
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Confirm our oracle detects the initial clash
    assert len(check_steric_clashes(parse_pdb(inp), include_hetatm=True)) > 0

    out = tmp_path / "het_fixed.pdb"
    sys_out = cgback.backmap(cgback.load(inp), model="S", fix_structure_model="S", seed=42, skip_sampling=True)
    cgback.write(sys_out, out)
    parsed = parse_pdb(out)
    assert check_steric_clashes(parsed, include_hetatm=True) == []


def test_T1_F4_06_fix_structure_fresh_xt_and_accurate_counts(tmp_path: Path) -> None:
    out = tmp_path / "1a0s_s.pdb"
    res = run_cli(
        [str(DATA_DIR / "cg_1a0s.pdb"), "-o", str(out), "-m", "S", "--fix-structure-model", "S", "-v", "-s", "42"],
        cwd=tmp_path,
        timeout=240.0,
    )
    assert res.returncode == 0, res.stderr
    parsed = parse_pdb(out)
    assert_physical_invariants(parsed, max_peptide_outlier_fraction=0.12)
    combined = res.stdout + res.stderr
    # Verify non-negative numeric counts appear in verbose structure fixing logs
    assert re.search(r"iteration|clash|penetration|chiral", combined, re.IGNORECASE)
    assert not re.search(r"-\d+\s+(clash|penetration|chiral)", combined, re.IGNORECASE)


# --- F5: Dataset, Diffusion, EGNN & Schedulers ---

def test_T1_F5_01_no_ddim_single_diffuser_no_abc() -> None:
    import abc

    import cgback.diffuser as d

    assert not hasattr(d, "DDIM")
    assert hasattr(d, "Diffuser") or hasattr(d, "DDPM")
    diffuser_cls = getattr(d, "Diffuser", None) or getattr(d, "DDPM")
    assert abc.ABC not in diffuser_cls.__mro__


def test_T1_F5_02_deterministic_seeding_and_seed_sensitivity() -> None:
    import cgback

    s_in = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    out0a = cgback.backmap(s_in, model="S", device="cpu", seed=0)
    out0b = cgback.backmap(s_in, model="S", device="cpu", seed=0)
    out1 = cgback.backmap(s_in, model="S", device="cpu", seed=1)

    assert np.allclose(out0a.heavy_coordinates, out0b.heavy_coordinates, atol=1e-6, equal_nan=True)
    assert float(np.nanmax(np.abs(out0a.heavy_coordinates - out1.heavy_coordinates))) > 0.1


def test_T1_F5_03_ignore_existing_regenerates_all_non_ca() -> None:
    import cgback

    s_in = cgback.load(DATA_DIR / "cg_ignore.pdb")
    out_keep = cgback.backmap(s_in, model="S", device="cpu", seed=42, ignore_existing=False)
    out_regen = cgback.backmap(s_in, model="S", device="cpu", seed=42, ignore_existing=True)

    assert np.allclose(out_keep.heavy_coordinates, s_in.heavy_coordinates, atol=1e-5, equal_nan=True)
    # CA (index 1 in heavy_coordinates) preserved, non-CA regenerated
    assert np.allclose(out_regen.heavy_coordinates[:, 1, :], s_in.heavy_coordinates[:, 1, :], atol=1e-3)
    assert float(np.nanmax(np.abs(out_regen.heavy_coordinates - s_in.heavy_coordinates))) > 0.1


def test_T1_F5_04_skip_pipeline_stage_flags(tmp_path: Path) -> None:
    inp = str(DATA_DIR / "cg_2lcn.pdb")

    out_a = tmp_path / "skip_all.pdb"
    res_a = run_cli([inp, "-o", str(out_a), "-m", "S", "--skip-sampling", "--skip-add-hydrogen", "--skip-fix-structure"], cwd=tmp_path)
    assert res_a.returncode == 0
    pa = parse_pdb(out_a)
    assert all(list(r.atoms.keys()) == ["CA"] for r in pa.residues)

    out_b = tmp_path / "skip_h_fix.pdb"
    res_b = run_cli([inp, "-o", str(out_b), "-m", "S", "--skip-add-hydrogen", "--skip-fix-structure"], cwd=tmp_path)
    assert res_b.returncode == 0
    pb = parse_pdb(out_b)
    assert all(not _is_protein_hydrogen(a) for a in pb.atoms)
    assert all(len(r.atoms) >= 4 for r in pb.residues)

    out_c = tmp_path / "skip_fix.pdb"
    res_c = run_cli([inp, "-o", str(out_c), "-m", "S", "--skip-fix-structure"], cwd=tmp_path)
    assert res_c.returncode == 0
    pc = parse_pdb(out_c)
    assert any(_is_protein_hydrogen(a) for a in pc.atoms)


def test_T1_F5_05_batch_size_invariance_1_vs_1024(tmp_path: Path) -> None:
    import inspect

    import cgback

    params = inspect.signature(cgback.backmap).parameters
    batch_kw = "batch_size" if "batch_size" in params else "batch"
    s_in = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    outs = {}
    for b in (1, 4, 64, 1024):
        res = cgback.backmap(s_in, model="S", device="cpu", seed=42, skip_fix_structure=True, **{batch_kw: b})
        out_p = tmp_path / f"b_{b}.pdb"
        cgback.write(res, out_p)
        parsed = parse_pdb(out_p)
        assert len(parsed.residues) == 19
        assert check_all_finite_coords(parsed) == []
        outs[b] = res.heavy_coordinates

    # Both 64 and 1024 process all 19 residues in a single batch -> identical batch centering & RNG consumption
    assert np.allclose(outs[64], outs[1024], atol=1e-6, equal_nan=True)


def test_T1_F5_06_verbose_false_suppresses_progress_bar(tmp_path: Path) -> None:
    inp = str(DATA_DIR / "cg_2lcn.pdb")
    out_quiet = tmp_path / "quiet.pdb"
    res_quiet = run_cli([inp, "-o", str(out_quiet), "-m", "S", "-d", "cpu"], cwd=tmp_path)
    assert res_quiet.returncode == 0
    assert (res_quiet.stdout + res_quiet.stderr).strip() == ""

    out_verb = tmp_path / "verb.pdb"
    res_verb = run_cli([inp, "-o", str(out_verb), "-m", "S", "-d", "cpu", "-v"], cwd=tmp_path)
    assert res_verb.returncode == 0
    assert len((res_verb.stdout + res_verb.stderr).strip()) > 0


# --- F6: Checkpoints, OpenMM Boundary & Packaging ---

def test_T1_F6_01_slim_checkpoints_and_removed_artifacts() -> None:
    ckpt_dir = REPO_ROOT / "src" / "cgback" / "checkpoints"
    files = sorted(ckpt_dir.glob("*.pt"))
    names = [f.name for f in files]
    assert len(files) == 3, f"Expected 3 checkpoints, found {names}"
    assert not any("steps-010" in n for n in names)
    for layer_tag in ("layers-002", "layers-003", "layers-004"):
        assert any(layer_tag in n for n in names), f"Missing {layer_tag} checkpoint"
    assert not (REPO_ROOT / "MANIFEST.in").exists()

    total_bytes = sum(f.stat().st_size for f in files)
    assert total_bytes < 8_000_000, f"Checkpoints not slimmed: {total_bytes} bytes"

    for f in files:
        obj = torch.load(f, map_location="cpu", weights_only=True)
        assert isinstance(obj, dict)
        for forbidden in ("optimizer", "scheduler", "rng", "epoch"):
            assert forbidden not in obj, f"Slim checkpoint {f.name} still contains {forbidden}"


def test_T1_F6_02_runs_cleanly_without_openmm_installed(tmp_path: Path) -> None:
    out_p = tmp_path / "no_openmm.pdb"
    code = (
        "import sys; sys.modules['openmm']=None; sys.modules['openmm.app']=None; "
        "import cgback; "
        f"s = cgback.backmap(cgback.load({repr(str(DATA_DIR / 'cg_2lcn.pdb'))}), model='S', device='cpu', seed=42); "
        f"cgback.write(s, {repr(str(out_p))})"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    parsed = parse_pdb(out_p)
    assert len(parsed.residues) == 19
    assert_physical_invariants(parsed, max_peptide_outlier_fraction=0.20)


def test_T1_F6_03_openmm_minimization_in_memory_and_logger_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _mock_openmm(monkeypatch) as tracker:
        import cgback
        import cgback.minimization as min_mod

        fn = getattr(min_mod, "minimize_energy", None) or getattr(min_mod, "energy_minimization")
        sys_aa = cgback.backmap(cgback.load(DATA_DIR / "cg_2lcn.pdb"), model="S", device="cpu", seed=42)
        monkeypatch.chdir(tmp_path)
        before_cifs = set(tmp_path.glob("*.cif"))
        fn(sys_aa, logger=None)
        after_cifs = set(tmp_path.glob("*.cif"))

        assert tracker["topology_created"] is True
        assert tracker["atoms_added"] > 0
        assert tracker["pdbx_called"] is False
        assert tracker["minimized_called"] is True
        assert after_cifs == before_cifs


def test_T1_F6_04_pyproject_changes_ci_ruff_metadata() -> None:
    pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'version\s*=\s*["\']1\.2\.0["\']', pyproj)
    assert "[tool.ruff" in pyproj

    changes = (REPO_ROOT / "CHANGES.md").read_text(encoding="utf-8")
    assert "1.2.0" in changes
    assert "--diffuser" in changes

    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.exists()
    ci_text = ci_path.read_text(encoding="utf-8")
    for os_name in ("ubuntu-latest", "macos-latest", "windows-latest"):
        assert os_name in ci_text

    uv_lock = (REPO_ROOT / "uv.lock").read_text(encoding="utf-8")
    pylock = (REPO_ROOT / "pylock.toml").read_text(encoding="utf-8")
    assert "1.2.0" in uv_lock

    toml_loader: Any = None
    if sys.version_info >= (3, 11):
        import tomllib as toml_loader
    else:
        try:
            import tomli as toml_loader  # type: ignore[import-not-found]
        except ImportError:
            toml_loader = None

    if toml_loader is not None:
        pylock_data = toml_loader.loads(pylock)
        assert pylock_data.get("lock-version")
        packages = pylock_data.get("packages", [])
        assert len(packages) > 1, f"Expected non-empty packages in pylock.toml, got {len(packages)}"
        cgback_pkgs = [p for p in packages if p.get("name") == "cgback"]
        assert len(cgback_pkgs) == 1, f"Expected single cgback entry in pylock.toml, got {cgback_pkgs}"
        cgback_dir = cgback_pkgs[0].get("directory", {})
        assert cgback_dir.get("path") == "."
        assert cgback_dir.get("editable") is True
    else:
        assert re.search(r'(?m)^lock-version\s*=\s*"[^"]+"\s*$', pylock)
        pkg_blocks = re.findall(r"(?ms)^\[\[packages\]\]\s*\n(.*?)(?=^\[\[packages\]\]|\Z)", pylock)
        assert len(pkg_blocks) > 1, f"Expected non-empty [[packages]] entries in pylock.toml, got {len(pkg_blocks)}"
        cgback_blocks = [b for b in pkg_blocks if re.search(r'(?m)^name\s*=\s*"cgback"\s*$', b)]
        assert len(cgback_blocks) == 1, f"Expected single cgback [[packages]] block, got {len(cgback_blocks)}"
        dir_match = re.search(r"(?m)^directory\s*=\s*\{([^}]*)\}\s*$", cgback_blocks[0])
        assert dir_match is not None, f"Expected inline directory table in pylock.toml cgback block:\n{cgback_blocks[0]}"
        dir_body = dir_match.group(1)
        assert re.search(r'(?:^|,)\s*path\s*=\s*"\."\s*(?:,|$)', dir_body)
        assert re.search(r"(?:^|,)\s*editable\s*=\s*true\s*(?:,|$)", dir_body)


def test_T1_F6_05_ruff_check_passes(tmp_path: Path) -> None:
    pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "[tool.ruff" in pyproj

    ruff_cache = tmp_path / "ruff_cache"
    uv_env = os.environ.copy()
    uv_env["UV_TOOL_DIR"] = str(tmp_path / "uv_tools")
    uv_env["UV_TOOL_BIN_DIR"] = str(tmp_path / "uv_bin")

    ruff_cmd: list[str] | None = None
    ruff_env: dict[str, str] | None = None

    ruff_bin = shutil.which("ruff")
    if ruff_bin is not None:
        ruff_cmd = [ruff_bin]
    else:
        mod_probe = subprocess.run(
            [sys.executable, "-m", "ruff", "--version"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if mod_probe.returncode == 0:
            ruff_cmd = [sys.executable, "-m", "ruff"]
        else:
            uvx_bin = shutil.which("uvx")
            uv_bin = shutil.which("uv")
            uvx_prefix = [uvx_bin] if uvx_bin is not None else ([uv_bin, "tool", "run"] if uv_bin is not None else None)
            if uvx_prefix is not None:
                off_probe = subprocess.run(
                    [*uvx_prefix, "--offline", "ruff", "--version"],
                    cwd=REPO_ROOT,
                    env=uv_env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if off_probe.returncode == 0:
                    ruff_cmd = [*uvx_prefix, "--offline", "ruff"]
                    ruff_env = uv_env

            if ruff_cmd is None:
                uv_cache_env = os.environ.get("UV_CACHE_DIR", "").strip()
                uv_cache_root = Path(uv_cache_env) if uv_cache_env else (Path.home() / ".cache" / "uv")
                archive_root = uv_cache_root / "archive-v0"
                if archive_root.is_dir():
                    for cand in sorted(archive_root.glob("*/ruff-*.data/scripts/ruff*"), reverse=True):
                        if cand.is_file() and os.access(cand, os.X_OK):
                            arch_probe = subprocess.run(
                                [str(cand), "--version"],
                                cwd=REPO_ROOT,
                                capture_output=True,
                                text=True,
                                timeout=30,
                            )
                            if arch_probe.returncode == 0:
                                ruff_cmd = [str(cand)]
                                break

            if ruff_cmd is None and uvx_prefix is not None:
                on_probe = subprocess.run(
                    [*uvx_prefix, "ruff", "--version"],
                    cwd=REPO_ROOT,
                    env=uv_env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if on_probe.returncode == 0:
                    ruff_cmd = [*uvx_prefix, "ruff"]
                    ruff_env = uv_env

    if ruff_cmd is None:
        pytest.fail(
            "No runnable ruff found (checked PATH, python -m ruff, uvx --offline ruff, "
            "uv archive cache, and uvx ruff); cannot verify ruff check"
        )

    res = subprocess.run(
        [*ruff_cmd, "check", "--cache-dir", str(ruff_cache), "."],
        cwd=REPO_ROOT,
        env=ruff_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, f"ruff check failed:\n{res.stdout}\n{res.stderr}"

    res_e2e = subprocess.run(
        [
            *ruff_cmd,
            "check",
            "--isolated",
            "--select",
            "E,F,W,I,UP",
            "--ignore",
            "E501",
            "--target-version",
            "py310",
            "--cache-dir",
            str(ruff_cache),
            "tests/test_e2e_v120.py",
        ],
        cwd=REPO_ROOT,
        env=ruff_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_e2e.returncode == 0, f"ruff check on tests/test_e2e_v120.py failed:\n{res_e2e.stdout}\n{res_e2e.stderr}"


def test_T1_F6_06_wheel_and_sdist_include_checkpoints(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    uv_bin = shutil.which("uv")
    if uv_bin is not None:
        res = _run_uv_build(uv_bin, ["--out-dir", str(dist_dir)], REPO_ROOT)
    else:
        res = subprocess.run([sys.executable, "-m", "build", "--outdir", str(dist_dir)], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr

    wheels = list(dist_dir.glob("*.whl"))
    sdists = list(dist_dir.glob("*.tar.gz"))
    assert len(wheels) == 1 and len(sdists) == 1

    with zipfile.ZipFile(wheels[0]) as zf:
        names = zf.namelist()
        ckpts = [n for n in names if n.startswith("cgback/checkpoints/") and n.endswith(".pt")]
        assert len(ckpts) == 3, f"Expected 3 wheel checkpoints, got {ckpts}"
        assert not any("steps-010" in n for n in names)
        assert "cgback/__init__.py" in names
        assert "cgback/topology.py" in names

    with tarfile.open(sdists[0], "r:gz") as tf:
        snames = tf.getnames()
        s_ckpts = [n for n in snames if "checkpoints/" in n and n.endswith(".pt")]
        assert len(s_ckpts) == 3, f"Expected 3 sdist checkpoints, got {s_ckpts}"
        assert not any("MANIFEST.in" in n for n in snames)


# ===========================================================================
# TIER 2: Boundary & Corner Cases (36 tests — 6 per feature F1-F6)
# ===========================================================================

# --- F1: CLI Boundary & Error Cases ---

def test_T2_F1_01_empty_pdb_and_zero_residue_guard(tmp_path: Path) -> None:
    empty = tmp_path / "empty.pdb"
    empty.write_text("", encoding="utf-8")
    norec = tmp_path / "norecords.pdb"
    norec.write_text("HEADER    EMPTY\nEND\n", encoding="utf-8")
    out = tmp_path / "out.pdb"

    for p in (empty, norec):
        res = run_cli([str(p), "-o", str(out)], cwd=tmp_path)
        assert res.returncode == 1
        assert not out.exists()


def test_T2_F1_02_nonexistent_input_and_unsupported_input_ext(tmp_path: Path) -> None:
    out = tmp_path / "out.pdb"
    res1 = run_cli([str(tmp_path / "does_not_exist.pdb"), "-o", str(out)], cwd=tmp_path)
    assert res1.returncode == 1

    mol2 = tmp_path / "bad.mol2"
    mol2.write_text("@<TRIPOS>MOLECULE\n", encoding="utf-8")
    res2 = run_cli([str(mol2), "-o", str(out)], cwd=tmp_path)
    assert res2.returncode == 1


def test_T2_F1_03_custom_model_missing_checkpoint_file(tmp_path: Path) -> None:
    out = tmp_path / "out.pdb"
    res = run_cli(
        [
            str(DATA_DIR / "cg_2lcn.pdb"),
            "-m", "C",
            "--custom-model-checkpoint-path", str(tmp_path / "missing.pt"),
            "--custom-model-num-timesteps", "20",
            "--custom-model-num-layers", "2",
            "--custom-model-dim-hidden", "128",
            "--custom-model-cutoff", "8.0",
            "-o", str(out),
        ],
        cwd=tmp_path,
    )
    assert res.returncode == 1
    assert not out.exists()


def test_T2_F1_04_invalid_num_timesteps_zero_or_negative(tmp_path: Path) -> None:
    out = tmp_path / "out.pdb"
    for bad_n in ("0", "-5"):
        res = run_cli([str(DATA_DIR / "cg_2lcn.pdb"), "-n", bad_n, "-o", str(out)], cwd=tmp_path)
        assert res.returncode != 0
        assert not out.exists()


def test_T2_F1_05_fix_structure_max_iterations_zero_and_one(tmp_path: Path) -> None:
    out0 = tmp_path / "iter0.pdb"
    res0 = run_cli(
        [str(DATA_DIR / "cg_1a0s.pdb"), "-o", str(out0), "-m", "S", "--fix-structure-max-iterations", "0", "-v"],
        cwd=tmp_path,
    )
    assert res0.returncode == 0
    assert out0.exists()

    out1 = tmp_path / "iter1.pdb"
    res1 = run_cli(
        [str(DATA_DIR / "cg_1a0s.pdb"), "-o", str(out1), "-m", "S", "--fix-structure-max-iterations", "1", "-v"],
        cwd=tmp_path,
    )
    assert res1.returncode == 0
    assert out1.exists()
    combined = (res1.stdout + res1.stderr).lower()
    if check_steric_clashes(parse_pdb(out1)) or check_ring_penetrations(parse_pdb(out1)):
        assert any(w in combined for w in ("warn", "unsolved", "remaining", "max"))


def test_T2_F1_06_energy_minimization_without_openmm_errors_cleanly(tmp_path: Path) -> None:
    out = tmp_path / "min_fail.pdb"
    code = (
        "import sys; sys.modules['openmm']=None; sys.modules['openmm.app']=None; "
        "from cgback.backmapper_app import main; "
        f"sys.argv = ['cgback', {repr(str(DATA_DIR / 'cg_2lcn.pdb'))}, '-e', '-m', 'S', '-o', {repr(str(out))}]; "
        "main()"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert res.returncode == 1
    assert "modulenotfounderror" not in (res.stderr.lower().splitlines()[-1] if res.stderr.strip() else "")
    assert "openmm" in (res.stdout + res.stderr).lower()


# --- F2: Library API Boundary & Error Cases ---

def test_T2_F2_01_load_empty_pdb_raises_typed_error(tmp_path: Path) -> None:
    import cgback

    empty_pdb = tmp_path / "empty.pdb"
    empty_pdb.write_text("", encoding="utf-8")
    comment_cif = tmp_path / "empty.cif"
    comment_cif.write_text("data_EMPTY\n#\n", encoding="utf-8")

    for p in (empty_pdb, comment_cif):
        with pytest.raises(cgback.CGBackError):
            cgback.load(p)


def test_T2_F2_02_system_clone_and_slicing_with_none_metadata() -> None:
    import cgback

    s = cgback.System(
        chain_ids=np.array([0, 0], dtype=np.int32),
        residue_types=np.array([0, 7], dtype=np.int32),  # ALA, GLY
        loc_types=np.array([1, 2], dtype=np.int32),
        heavy_coordinates=np.array(
            [
                [[0.0, 0.0, 0.0]] * 1 + [[0.0, 0.0, 0.0]] + [[0.0, 0.0, 0.0]] * 13,
                [[0.0, 0.0, 0.0]] * 1 + [[3.8, 0.0, 0.0]] + [[0.0, 0.0, 0.0]] * 13,
            ],
            dtype=np.float32,
        ),
        hydrogen_coordinates=np.zeros((2, 16, 3), dtype=np.float32),
        heavy_mask=np.ones((2,), dtype=bool),
        hydrogen_mask=np.ones((2,), dtype=bool),
    )
    cloned = s.clone()
    assert cloned is not s
    out = cgback.backmap(s, model="S", device="cpu", seed=42)
    assert len(out.residue_types) == 2


def test_T2_F2_03_single_residue_system_backmap(tmp_path: Path) -> None:
    import cgback

    inp = tmp_path / "single_ala.pdb"
    inp.write_text(make_helix_ca_pdb(["ALA"]), encoding="utf-8")
    out = tmp_path / "single_ala_out.pdb"
    cgback.write(cgback.backmap(cgback.load(inp), model="S", device="cpu", seed=42), out)
    parsed = parse_pdb(out)
    assert len(parsed.residues) == 1
    r = parsed.residues[0]
    for aname in ("N", "CA", "C", "O", "OXT", "CB", "H1", "H2", "H3"):
        assert aname in r.atoms
    assert_physical_invariants(parsed)


def test_T2_F2_04_skip_redundant_model_reload_when_models_match(tmp_path: Path) -> None:
    import cgback

    bm_same = cgback.Backmapper(model="S", fix_structure_model="S", device="cpu")
    s_clash = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    out_same = bm_same.backmap(s_clash, seed=42)
    out_p = tmp_path / "same.pdb"
    cgback.write(out_same, out_p)
    assert check_steric_clashes(parse_pdb(out_p)) == []

    # Different fix_structure_model must NOT overwrite primary model S on subsequent calls
    bm_diff = cgback.Backmapper(model="S", fix_structure_model="M", device="cpu")
    bm_fresh = cgback.Backmapper(model="S", fix_structure_model="M", device="cpu")
    pen_pdb = tmp_path / "pen.pdb"
    pen_pdb.write_text(make_ring_penetration_pdb("GLN"), encoding="utf-8")
    _ = bm_diff.backmap(cgback.load(pen_pdb), skip_sampling=True, seed=42)
    res_after = bm_diff.backmap(cgback.load(DATA_DIR / "cg_2lcn.pdb"), seed=42, skip_fix_structure=True)
    res_ref = bm_fresh.backmap(cgback.load(DATA_DIR / "cg_2lcn.pdb"), seed=42, skip_fix_structure=True)
    assert np.allclose(res_after.heavy_coordinates, res_ref.heavy_coordinates, atol=1e-6, equal_nan=True)


def test_T2_F2_05_non_existing_device_or_invalid_model_code() -> None:
    import cgback

    with pytest.raises((cgback.CGBackError, ValueError)):
        cgback.Backmapper(model="XL")
    with pytest.raises((cgback.CGBackError, ValueError)):
        cgback.Backmapper(model="S", device="tpu")


def test_T2_F2_06_backmap_empty_system_direct_construction() -> None:
    import cgback

    empty_sys = cgback.System(
        chain_ids=np.zeros((0,), dtype=np.int32),
        residue_types=np.zeros((0,), dtype=np.int32),
        loc_types=np.zeros((0,), dtype=np.int32),
        heavy_coordinates=np.zeros((0, 15, 3), dtype=np.float32),
        hydrogen_coordinates=np.zeros((0, 16, 3), dtype=np.float32),
        heavy_mask=np.zeros((0,), dtype=bool),
        hydrogen_mask=np.zeros((0,), dtype=bool),
    )
    with pytest.raises(cgback.CGBackError):
        cgback.backmap(empty_sys, model="S", device="cpu")


# --- F3: PDB/mmCIF I/O Boundary & Corner Cases ---

def test_T2_F3_01_multi_model_pdb_parses_first_only_and_warns(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    import cgback

    m1 = [_pdb_line(i + 1, "CA", "ALA", "A", i + 1, (0.0, 0.0, 1.5 * i), element="C") for i in range(3)]
    m2 = [_pdb_line(i + 1, "CA", "ALA", "A", i + 1, (100.0, 0.0, 1.5 * i), element="C") for i in range(3)]
    pdb_text = "\n".join(["MODEL        1", *m1, "TER", "ENDMDL", "MODEL        2", *m2, "TER", "ENDMDL", "END"]) + "\n"
    inp = tmp_path / "multi.pdb"
    inp.write_text(pdb_text, encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        s_in = cgback.load(inp)
    assert any("model" in rec.message.lower() for rec in caplog.records)

    out = tmp_path / "multi_out.pdb"
    cgback.write(cgback.backmap(s_in, model="S", seed=42), out)
    parsed = parse_pdb(out)
    assert parsed.num_models <= 1
    assert len(parsed.residues) == 3
    assert all(r.atoms["CA"][0] < 10.0 for r in parsed.residues)


def test_T2_F3_02_multi_model_cif_parses_first_only_and_warns(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    import cgback

    cif_text = "\n".join(
        [
            "data_MULTI",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_asym_id",
            "_atom_site.label_seq_id",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.occupancy",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.pdbx_PDB_model_num",
            "ATOM 1 C CA . ALA A 1 0.0 0.0 0.0 1.0 0.0 1",
            "ATOM 2 C CA . ALA A 2 2.3 2.0 1.5 1.0 0.0 1",
            "ATOM 3 C CA . ALA A 3 0.0 3.0 3.0 1.0 0.0 1",
            "ATOM 4 C CA . ALA A 1 100.0 0.0 0.0 1.0 0.0 2",
            "ATOM 5 C CA . ALA A 2 102.3 2.0 1.5 1.0 0.0 2",
            "ATOM 6 C CA . ALA A 3 100.0 3.0 3.0 1.0 0.0 2",
        ]
    ) + "\n"
    inp = tmp_path / "multi.cif"
    inp.write_text(cif_text, encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        s_in = cgback.load(inp)
    assert any("model" in rec.message.lower() for rec in caplog.records)

    out = tmp_path / "multi_out.cif"
    cgback.write(cgback.backmap(s_in, model="S", seed=42), out)
    parsed = parse_cif(out)
    assert parsed.num_models == 1
    assert len(parsed.residues) == 3
    assert all(r.atoms["CA"][0] < 10.0 for r in parsed.residues)


def test_T2_F3_03_single_residue_chain_boundaries(tmp_path: Path) -> None:
    import cgback

    lines = [
        _pdb_line(1, "CA", "GLY", "A", 1, (0.0, 0.0, 0.0), element="C"),
        "TER",
        _pdb_line(2, "CA", "ALA", "B", 1, (10.0, 0.0, 0.0), element="C"),
        _pdb_line(3, "CA", "ALA", "B", 2, (12.3, 2.3, 1.5), element="C"),
        _pdb_line(4, "CA", "ALA", "B", 3, (10.0, 4.6, 3.0), element="C"),
        "TER",
        _pdb_line(5, "CA", "VAL", "C", 1, (25.0, 0.0, 0.0), element="C"),
        "TER",
        "END",
    ]
    inp = tmp_path / "single_chains.pdb"
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "single_chains_out.pdb"
    cgback.write(cgback.backmap(cgback.load(inp), model="S", seed=42), out)

    parsed = parse_pdb(out)
    assert [r.chain for r in parsed.residues] == ["A", "B", "B", "B", "C"]
    assert len(parsed.ters) >= 3
    for single_res in (parsed.residues[0], parsed.residues[4]):
        assert "OXT" in single_res.atoms
        assert all(h in single_res.atoms for h in ("H1", "H2", "H3"))


def test_T2_F3_04_missing_loop_ca_ca_chain_break(tmp_path: Path) -> None:
    import cgback

    seg1 = [_pdb_line(i + 1, "CA", "ALA", "A", i + 1, (2.3 * math.cos(i * 1.745), 2.3 * math.sin(i * 1.745), 1.5 * i), element="C") for i in range(3)]
    seg2 = [_pdb_line(i + 4, "CA", "ALA", "A", i + 4, (20.0 + 2.3 * math.cos(i * 1.745), 2.3 * math.sin(i * 1.745), 1.5 * i), element="C") for i in range(3)]
    inp = tmp_path / "loop_break.pdb"
    inp.write_text("\n".join(seg1 + seg2 + ["TER", "END"]) + "\n", encoding="utf-8")

    out = tmp_path / "loop_break_out.pdb"
    cgback.write(cgback.backmap(cgback.load(inp), model="M", seed=42), out)
    parsed = parse_pdb(out)
    assert len(parsed.residues) == 6
    # Residues 3 and 4 should be treated as disconnected termini across the 20 A gap
    assert "OXT" in parsed.residues[2].atoms
    assert all(h in parsed.residues[3].atoms for h in ("H1", "H2", "H3"))
    assert_physical_invariants(parsed, max_peptide_outlier_fraction=0.50)


def test_T2_F3_05_negative_resnum_and_large_serial_pdb_formatting(tmp_path: Path) -> None:
    import cgback

    lines = []
    for idx in range(11):
        rnum = -5 + idx
        x = 2.3 * math.cos(idx * 1.745)
        y = 2.3 * math.sin(idx * 1.745)
        z = 1.5 * idx
        lines.append(_pdb_line(99995 + idx, "CA", "ALA", "A", rnum, (x, y, z), element="C"))
    lines.extend(["TER", "END"])
    inp = tmp_path / "neg_res.pdb"
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out = tmp_path / "neg_res_out.pdb"
    cgback.write(cgback.backmap(cgback.load(inp), model="S", seed=42), out)
    parsed = parse_pdb(out)
    assert [r.resseq for r in parsed.residues] == list(range(-5, 6))
    for line in out.read_text(encoding="utf-8").splitlines():
        if line.startswith("ATOM"):
            assert len(line) >= 78
            assert line[21] == "A"
            # Fixed-width coordinate slice must parse cleanly as 3 floats
            _ = float(line[30:38]), float(line[38:46]), float(line[46:54])
            assert line[76:78].strip() in ("N", "C", "O", "H", "S")


def test_T2_F3_06_mmcif_reordered_columns_and_hetatm_preserved(tmp_path: Path) -> None:
    import cgback

    cif_text = "\n".join(
        [
            "data_REORDERED",
            "loop_",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.label_atom_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_asym_id",
            "_atom_site.label_seq_id",
            "_atom_site.group_PDB",
            "_atom_site.type_symbol",
            "_atom_site.id",
            "0.0 0.0 0.0 CA ALA A 1 ATOM C 1",
            "2.3 2.0 1.5 CA GLY A 2 ATOM C 2",
            "0.0 3.0 3.0 CA VAL A 3 ATOM C 3",
            "15.0 15.0 15.0 MG MG B 901 HETATM MG 4",
        ]
    ) + "\n"
    inp = tmp_path / "reordered.cif"
    inp.write_text(cif_text, encoding="utf-8")

    out = tmp_path / "reordered_out.cif"
    cgback.write(cgback.backmap(cgback.load(inp), model="S", seed=42), out)
    parsed = parse_cif(out)
    assert len(parsed.residues) == 3
    assert len(parsed.hetatms) == 1
    assert parsed.hetatms[0].resname == "MG"
    assert np.allclose(parsed.hetatms[0].coords, [15.0, 15.0, 15.0], atol=1e-2)


# --- F4: Structure Fixing Boundary & Corner Cases ---

def test_T2_F4_01_pro_gly_boundary_clash_same_chain_vs_cross_chain(tmp_path: Path) -> None:
    import cgback

    # (a) Same-chain adjacent PRO A 1 and ALA A 2: sidechain-vs-sidechain CG(PRO) at 0.70 A from CB(ALA) must be fixed
    ca1 = np.array([0.0, 0.0, 0.0])
    bb1 = _make_l_backbone(ca1, np.array([-1.0, 0.8, 0.0]), np.array([0.7, 0.7, 0.0]))
    ca2 = np.array([3.8, 0.0, 0.0])
    bb2 = _make_l_backbone(ca2, np.array([0.0, -0.5, 1.0]), np.array([0.0, 1.0, 0.3]))
    u1 = (ca2 - bb2["C"]) / np.linalg.norm(ca2 - bb2["C"])
    u2 = (bb2["O"] - bb2["C"]) / np.linalg.norm(bb2["O"] - bb2["C"])
    oxt_dir = -(u1 + u2)
    oxt2 = bb2["C"] + 1.24 * (oxt_dir / np.linalg.norm(oxt_dir))
    pro_cg = bb2["CB"] + np.array([-0.70, 0.0, 0.0])
    pro_cd = bb1["N"] + np.array([0.0, -1.3, -0.3])

    lines_same = [
        _pdb_line(1, "N", "PRO", "A", 1, bb1["N"], element="N"),
        _pdb_line(2, "CA", "PRO", "A", 1, ca1, element="C"),
        _pdb_line(3, "C", "PRO", "A", 1, bb1["C"], element="C"),
        _pdb_line(4, "O", "PRO", "A", 1, bb1["O"], element="O"),
        _pdb_line(5, "CB", "PRO", "A", 1, bb1["CB"], element="C"),
        _pdb_line(6, "CG", "PRO", "A", 1, pro_cg, element="C"),
        _pdb_line(7, "CD", "PRO", "A", 1, pro_cd, element="C"),
        _pdb_line(8, "N", "ALA", "A", 2, bb2["N"], element="N"),
        _pdb_line(9, "CA", "ALA", "A", 2, ca2, element="C"),
        _pdb_line(10, "C", "ALA", "A", 2, bb2["C"], element="C"),
        _pdb_line(11, "O", "ALA", "A", 2, bb2["O"], element="O"),
        _pdb_line(12, "OXT", "ALA", "A", 2, oxt2, element="O"),
        _pdb_line(13, "CB", "ALA", "A", 2, bb2["CB"], element="C"),  # 0.70 A from PRO CG!
        "TER",
        "END",
    ]
    p_same = tmp_path / "same_chain_pg.pdb"
    p_same.write_text("\n".join(lines_same) + "\n", encoding="utf-8")
    assert len(check_steric_clashes(parse_pdb(p_same))) > 0

    out_same = tmp_path / "same_chain_pg_out.pdb"
    cgback.write(
        cgback.backmap(cgback.load(p_same), model="S", fix_structure_model="S", seed=42, skip_sampling=True),
        out_same,
    )
    assert check_steric_clashes(parse_pdb(out_same)) == []

    # (b) Cross-chain PRO A 1 and GLY B 1: O(PRO A 1) at 0.90 A from N(GLY B 1) (backbone clash across chains!)
    lines_cross = [
        _pdb_line(1, "N", "PRO", "A", 1, (-1.0, 1.0, 0.0), element="N"),
        _pdb_line(2, "CA", "PRO", "A", 1, (0.0, 0.0, 0.0), element="C"),
        _pdb_line(3, "C", "PRO", "A", 1, (1.4, 0.3, 0.0), element="C"),
        _pdb_line(4, "O", "PRO", "A", 1, (2.5, 0.0, 0.0), element="O"),
        _pdb_line(5, "CB", "PRO", "A", 1, (-0.3, -1.4, -0.5), element="C"),
        _pdb_line(6, "CG", "PRO", "A", 1, (-1.6, -1.0, -0.5), element="C"),
        _pdb_line(7, "CD", "PRO", "A", 1, (-1.9, 0.4, -0.2), element="C"),
        "TER",
        _pdb_line(8, "N", "GLY", "B", 1, (3.3, 0.0, 0.0), element="N"),  # 0.8 A from PRO A 1 O!
        _pdb_line(9, "CA", "GLY", "B", 1, (4.7, 0.0, 0.0), element="C"),
        _pdb_line(10, "C", "GLY", "B", 1, (5.5, 1.2, 0.0), element="C"),
        _pdb_line(11, "O", "GLY", "B", 1, (5.0, 2.3, 0.0), element="O"),
        "TER",
        "END",
    ]
    p_cross = tmp_path / "cross_chain_pg.pdb"
    p_cross.write_text("\n".join(lines_cross) + "\n", encoding="utf-8")
    assert len(check_steric_clashes(parse_pdb(p_cross))) > 0

    out_cross = tmp_path / "cross_chain_pg_out.pdb"
    cgback.write(
        cgback.backmap(cgback.load(p_cross), model="S", fix_structure_model="S", seed=42, skip_sampling=True),
        out_cross,
    )
    assert check_steric_clashes(parse_pdb(out_cross)) == []


def test_T2_F4_02_gln_and_glu_ring_penetration(tmp_path: Path) -> None:
    import cgback

    for kind in ("GLN", "GLU"):
        inp = tmp_path / f"pen_{kind}.pdb"
        inp.write_text(make_ring_penetration_pdb(kind), encoding="utf-8")
        assert len(check_ring_penetrations(parse_pdb(inp))) > 0

        out = tmp_path / f"pen_{kind}_fixed.pdb"
        sys_out = cgback.backmap(cgback.load(inp), model="S", fix_structure_model="M", seed=42, skip_sampling=True)
        cgback.write(sys_out, out)
        assert check_ring_penetrations(parse_pdb(out)) == []


def test_T2_F4_03_inter_residue_peptide_bond_c_n_penetration(tmp_path: Path) -> None:
    import cgback

    inp = tmp_path / "pen_pep.pdb"
    inp.write_text(make_ring_penetration_pdb("PEPTIDE"), encoding="utf-8")
    assert len(check_ring_penetrations(parse_pdb(inp))) > 0

    out = tmp_path / "pen_pep_fixed.pdb"
    sys_out = cgback.backmap(cgback.load(inp), model="S", fix_structure_model="M", seed=42, skip_sampling=True)
    cgback.write(sys_out, out)
    assert check_ring_penetrations(parse_pdb(out)) == []


def test_T2_F4_04_disulfide_cyx_sg_sg_without_hg(tmp_path: Path) -> None:
    import cgback

    for rname in ("CYS", "CYX"):
        inp = tmp_path / f"disulfide_{rname}.pdb"
        inp.write_text(make_disulfide_cys_pdb(rname), encoding="utf-8")
        out = tmp_path / f"disulfide_{rname}_out.pdb"
        sys_out = cgback.backmap(cgback.load(inp), model="S", seed=42, skip_sampling=True)
        cgback.write(sys_out, out)
        parsed = parse_pdb(out)
        # Disulfide pair (res 0 and res 2 in chain A) must NOT have HG
        assert "HG" not in parsed.residues[0].atoms
        assert "HG" not in parsed.residues[2].atoms
        # Isolated reduced CYS B 1 (res 3) MUST have HG with S-H ~1.34 A
        assert "HG" in parsed.residues[3].atoms
        sh_len = float(np.linalg.norm(parsed.residues[3].atoms["HG"] - parsed.residues[3].atoms["SG"]))
        assert 1.30 <= sh_len <= 1.38
        assert check_steric_clashes(parsed) == []


def test_T2_F4_05_zero_norm_collinear_hydrogen_placement(tmp_path: Path) -> None:
    import cgback

    lines = [
        _pdb_line(1, "N", "ALA", "A", 1, (-1.5, 0.0, 0.0), element="N"),
        _pdb_line(2, "CA", "ALA", "A", 1, (0.0, 0.0, 0.0), element="C"),
        _pdb_line(3, "C", "ALA", "A", 1, (1.5, 0.0, 0.0), element="C"),
        _pdb_line(4, "O", "ALA", "A", 1, (2.7, 0.0, 0.0), element="O"),
        _pdb_line(5, "CB", "ALA", "A", 1, (0.0, 0.0, 0.0), element="C"),
        "TER",
        "END",
    ]
    inp = tmp_path / "collinear.pdb"
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "collinear_out.pdb"
    sys_out = cgback.backmap(cgback.load(inp), model="S", seed=42, skip_sampling=True, skip_fix_structure=True)
    cgback.write(sys_out, out)
    assert check_all_finite_coords(parse_pdb(out)) == []


def test_T2_F4_06_trp_pro_his_tyr_cyclic_ring_order_penetration(tmp_path: Path) -> None:
    import cgback

    # TRP 6-ring in z=0 plane with a bond piercing near edge CE2-CZ2 shifted inward (inside cyclic hexagon, outside bowtie)
    trp_atoms = [
        ("N", (-3.5, 1.2, 0.5), "N"),
        ("CA", (-3.0, 0.0, 0.0), "C"),
        ("C", (-3.5, -1.2, 0.5), "C"),
        ("O", (-4.7, -1.2, 0.5), "O"),
        ("CB", (-1.8, 0.0, 0.0), "C"),
        ("CG", (-0.8, 0.8, 0.0), "C"),
        ("CD1", (-0.4, 2.1, 0.0), "C"),
        ("NE1", (0.9, 2.3, 0.0), "N"),
        ("CE2", (1.4, 1.0, 0.0), "C"),
        ("CD2", (0.4, 0.1, 0.0), "C"),
        ("CZ2", (2.7, 0.6, 0.0), "C"),
        ("CH2", (3.0, -0.7, 0.0), "C"),
        ("CZ3", (2.0, -1.6, 0.0), "C"),
        ("CE3", (0.7, -1.2, 0.0), "C"),
    ]
    # Cyclic center of TRP 6-ring is ~ (1.70, -0.32, 0.0); place GLN B 1 CD-NE2 piercing (1.70, -0.32, 0.0)
    lines = [_pdb_line(i + 1, n, "TRP", "A", 1, xyz, element=el) for i, (n, xyz, el) in enumerate(trp_atoms)]
    lines.append("TER")
    s = len(lines) + 1
    ca_b = np.array([3.5, 2.0, -2.5])
    bb_b = _make_l_backbone(ca_b, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.2]))
    gln_atoms = [
        ("N", bb_b["N"], "N"),
        ("CA", bb_b["CA"], "C"),
        ("C", bb_b["C"], "C"),
        ("O", bb_b["O"], "O"),
        ("CB", (2.5, 1.2, -2.0), "C"),
        ("CG", (1.9, 0.4, -1.4), "C"),
        ("CD", (1.70, -0.32, -0.70), "C"),
        ("OE1", (2.80, -0.32, -1.20), "O"),
        ("NE2", (1.70, -0.32, 0.70), "N"),
    ]
    for n, xyz, el in gln_atoms:
        lines.append(_pdb_line(s, n, "GLN", "B", 1, xyz, element=el))
        s += 1
    lines.extend(["TER", "END"])
    inp = tmp_path / "trp_pen.pdb"
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert len(check_ring_penetrations(parse_pdb(inp))) > 0

    out = tmp_path / "trp_pen_fixed.pdb"
    cgback.write(
        cgback.backmap(cgback.load(inp), model="S", fix_structure_model="M", seed=42, skip_sampling=True),
        out,
    )
    assert check_ring_penetrations(parse_pdb(out)) == []


# --- F5: Dataset, Diffusion, EGNN & Schedulers Boundary & Corner Cases ---

def test_T2_F5_01_over_256_neighbors_int32_guard(tmp_path: Path) -> None:
    # 1 CA-only center GLY + 260 complete all-atom GLY on a 7.2 A Fibonacci sphere -> center has 261 neighbors
    # (> 256, overflows uint8), while only the center residue is sampled so CPU runtime stays ~2s.
    lines = [_pdb_line(1, "CA", "GLY", "A", 1, (0.0, 0.0, 0.0), element="C"), "TER"]
    serial = 2
    n_shell = 260
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    radius = 7.2
    for k in range(n_shell):
        y = 1.0 - (k / float(n_shell - 1)) * 2.0
        r_xy = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden_angle * k
        ca = np.array([radius * math.cos(theta) * r_xy, radius * y, radius * math.sin(theta) * r_xy])
        bb = _make_l_backbone(ca, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        u1 = (ca - bb["C"]) / np.linalg.norm(ca - bb["C"])
        u2 = (bb["O"] - bb["C"]) / np.linalg.norm(bb["O"] - bb["C"])
        oxt_dir = -(u1 + u2)
        oxt = bb["C"] + 1.24 * (oxt_dir / np.linalg.norm(oxt_dir))
        for an, xyz, el in [
            ("N", bb["N"], "N"),
            ("CA", ca, "C"),
            ("C", bb["C"], "C"),
            ("O", bb["O"], "O"),
            ("OXT", oxt, "O"),
        ]:
            lines.append(_pdb_line(serial, an, "GLY", "B", k + 1, xyz, element=el))
            serial += 1
        lines.append("TER")
    lines.append("END")
    inp = tmp_path / "dense_261.pdb"
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out = tmp_path / "dense_261_out.pdb"
    res = run_cli(
        [str(inp), "-o", str(out), "-m", "S", "-n", "1", "-b", "64", "-d", "cpu", "-s", "42", "--skip-fix-structure"],
        cwd=tmp_path,
        timeout=60.0,
    )
    assert res.returncode == 0, res.stderr
    parsed = parse_pdb(out)
    assert len(parsed.residues) == 261
    assert check_all_finite_coords(parsed) == []


def test_T2_F5_02_masked_only_subset_preserves_unmasked_coords(tmp_path: Path) -> None:
    import cgback

    s_in = cgback.load(DATA_DIR / "cg_partial.pdb")
    out = tmp_path / "partial_s.pdb"
    cgback.write(cgback.backmap(s_in, model="S", device="cpu", seed=42, skip_fix_structure=True), out)

    p_in = parse_pdb(DATA_DIR / "cg_partial.pdb")
    p_out = parse_pdb(out)
    assert len(p_out.residues) == 3

    # LEU 1: all atoms preserved
    for aname, xyz in p_in.residues[0].atoms.items():
        assert np.allclose(p_out.residues[0].atoms[aname], xyz, atol=1e-3)
    # GLN 2: heavy atoms preserved and hydrogens added
    for aname, xyz in p_in.residues[1].atoms.items():
        assert np.allclose(p_out.residues[1].atoms[aname], xyz, atol=1e-3)
    assert "HE21" in p_out.residues[1].atoms and "HE22" in p_out.residues[1].atoms
    # ILE 3: backmapped all-atom + OXT
    assert "CB" in p_out.residues[2].atoms and "CD1" in p_out.residues[2].atoms and "OXT" in p_out.residues[2].atoms


def test_T2_F5_03_all_residues_already_complete_no_sampling_needed(tmp_path: Path) -> None:
    import cgback

    s_in = cgback.load(DATA_DIR / "aa_2lcn.pdb")
    out = tmp_path / "complete_out.pdb"
    sys_out = cgback.backmap(s_in, model="S", device="cpu", seed=42, ignore_existing=False)
    cgback.write(sys_out, out)
    assert np.allclose(sys_out.heavy_coordinates, s_in.heavy_coordinates, atol=1e-5, equal_nan=True)
    assert np.allclose(sys_out.hydrogen_coordinates, s_in.hydrogen_coordinates, atol=1e-5, equal_nan=True)
    assert len(parse_pdb(out).residues) == 19


def test_T2_F5_04_custom_num_timesteps_t1_scheduler_boundary(tmp_path: Path) -> None:
    out = tmp_path / "t1_out.pdb"
    res = run_cli([str(DATA_DIR / "cg_2lcn.pdb"), "-n", "1", "-m", "S", "-d", "cpu", "-o", str(out)], cwd=tmp_path)
    assert res.returncode == 0, res.stderr
    parsed = parse_pdb(out)
    assert len(parsed.residues) == 19
    assert check_all_finite_coords(parsed) == []


def test_T2_F5_05_egnn_batch_centering_fidelity_with_s_m_l(tmp_path: Path) -> None:
    import cgback

    # Shift cg_2lcn.pdb by +1000.0 A in all axes
    orig_lines = (DATA_DIR / "cg_2lcn.pdb").read_text(encoding="utf-8").splitlines()
    shifted_lines = []
    for line in orig_lines:
        if line.startswith("ATOM"):
            x = float(line[30:38]) + 1000.0
            y = float(line[38:46]) + 1000.0
            z = float(line[46:54]) + 1000.0
            shifted_lines.append(f"{line[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}")
        else:
            shifted_lines.append(line)
    shifted_pdb = tmp_path / "shifted_2lcn.pdb"
    shifted_pdb.write_text("\n".join(shifted_lines) + "\n", encoding="utf-8")

    s_orig = cgback.backmap(cgback.load(DATA_DIR / "cg_2lcn.pdb"), model="S", seed=42, skip_fix_structure=True)
    s_shift = cgback.backmap(cgback.load(shifted_pdb), model="S", seed=42, skip_fix_structure=True)

    rel_orig = s_orig.heavy_coordinates - s_orig.heavy_coordinates[:, 1:2, :]
    rel_shift = s_shift.heavy_coordinates - s_shift.heavy_coordinates[:, 1:2, :]
    assert np.allclose(rel_orig, rel_shift, atol=1e-2, equal_nan=True)


def test_T2_F5_06_single_gly_residue_minimal_atom_count(tmp_path: Path) -> None:
    import cgback

    inp = tmp_path / "gly1.pdb"
    inp.write_text(make_helix_ca_pdb(["GLY"]), encoding="utf-8")
    out = tmp_path / "gly1_out.pdb"
    cgback.write(cgback.backmap(cgback.load(inp), model="S", seed=42), out)
    parsed = parse_pdb(out)
    assert len(parsed.residues) == 1
    r = parsed.residues[0]
    for expected in ("N", "CA", "C", "O", "OXT", "H1", "H2", "H3", "HA2", "HA3"):
        assert expected in r.atoms, f"Missing {expected} in single GLY"
    assert_physical_invariants(parsed)


# --- F6: Checkpoints, OpenMM Boundary & Packaging Boundary ---

def test_T2_F6_01_packaged_checkpoints_load_with_weights_only_true() -> None:
    ckpt_dir = REPO_ROOT / "src" / "cgback" / "checkpoints"
    ckpts = sorted(ckpt_dir.glob("*.pt"))
    assert len(ckpts) == 3
    for ckpt in ckpts:
        loaded = torch.load(ckpt, map_location="cpu", weights_only=True)
        assert isinstance(loaded, dict) and "model" in loaded


def test_T2_F6_02_legacy_custom_checkpoint_fallback(tmp_path: Path) -> None:
    legacy_ckpt = _make_legacy_s_checkpoint(tmp_path / "legacy_s.pt")
    with pytest.raises(Exception):
        torch.load(legacy_ckpt, map_location="cpu", weights_only=True)

    out_legacy = tmp_path / "legacy_out.pdb"
    res = run_cli(
        [
            str(DATA_DIR / "cg_2lcn.pdb"),
            "-m", "C",
            "--custom-model-checkpoint-path", str(legacy_ckpt),
            "--custom-model-num-timesteps", "20",
            "--custom-model-num-layers", "2",
            "--custom-model-dim-hidden", "128",
            "--custom-model-cutoff", "8.0",
            "-s", "42",
            "-o", str(out_legacy),
        ],
        cwd=tmp_path,
    )
    assert res.returncode == 0, res.stderr

    out_std = tmp_path / "std_s_out.pdb"
    res_std = run_cli([str(DATA_DIR / "cg_2lcn.pdb"), "-m", "S", "-s", "42", "-o", str(out_std)], cwd=tmp_path)
    assert res_std.returncode == 0
    assert out_legacy.read_bytes() == out_std.read_bytes()


def test_T2_F6_03_corrupt_custom_checkpoint_fails_cleanly(tmp_path: Path) -> None:
    import cgback

    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"NOT_A_VALID_TORCH_CHECKPOINT_12345")
    out = tmp_path / "corrupt_out.pdb"
    res = run_cli(
        [
            str(DATA_DIR / "cg_2lcn.pdb"),
            "-m", "C",
            "--custom-model-checkpoint-path", str(corrupt),
            "--custom-model-num-timesteps", "20",
            "--custom-model-num-layers", "2",
            "--custom-model-dim-hidden", "128",
            "--custom-model-cutoff", "8.0",
            "-o", str(out),
        ],
        cwd=tmp_path,
    )
    assert res.returncode == 1
    assert not out.exists()

    with pytest.raises(cgback.CGBackError):
        cgback.Backmapper(
            model="C",
            custom_model_checkpoint_path=corrupt,
            custom_model_num_timesteps=20,
            custom_model_num_layers=2,
            custom_model_dim_hidden=128,
            custom_model_cutoff=8.0,
        )


def test_T2_F6_04_openmm_minimization_with_skip_add_hydrogen_and_logger_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) skip_add_hydrogen=True skips energy minimization cleanly even with energy_minimization=True
    with _mock_openmm(monkeypatch) as tracker:
        import cgback

        sys_out = cgback.backmap(
            cgback.load(DATA_DIR / "cg_2lcn.pdb"),
            model="S",
            energy_minimization=True,
            skip_add_hydrogen=True,
            seed=42,
        )
        assert len(sys_out.residue_types) == 19
        assert tracker["minimized_called"] is False

    # 2) OpenMMException with logger=None raises CGBackError (never AttributeError / SystemExit)
    with _mock_openmm(monkeypatch, raise_on_context=True):
        import cgback
        import cgback.minimization as min_mod

        fn = getattr(min_mod, "minimize_energy", None) or getattr(min_mod, "energy_minimization")
        sys_aa = cgback.backmap(cgback.load(DATA_DIR / "cg_2lcn.pdb"), model="S", seed=42)
        with pytest.raises((cgback.CGBackError, RuntimeError)) as exc_info:
            fn(sys_aa, logger=None)
        assert not isinstance(exc_info.value, AttributeError)


def test_T2_F6_05_custom_model_different_num_timesteps_10(tmp_path: Path) -> None:
    s_ckpt = _find_checkpoint_file("*layers-002*.pt")
    out = tmp_path / "custom_10.pdb"
    res = run_cli(
        [
            str(DATA_DIR / "cg_2lcn.pdb"),
            "-m", "C",
            "--custom-model-checkpoint-path", str(s_ckpt),
            "--custom-model-num-timesteps", "20",
            "-n", "10",
            "--custom-model-num-layers", "2",
            "--custom-model-dim-hidden", "128",
            "--custom-model-cutoff", "8.0",
            "-o", str(out),
        ],
        cwd=tmp_path,
    )
    assert res.returncode == 0, res.stderr
    parsed = parse_pdb(out)
    assert len(parsed.residues) == 19
    assert check_all_finite_coords(parsed) == []


def test_T2_F6_06_wheel_install_smoke_in_isolated_check(tmp_path: Path) -> None:
    dist_dir = tmp_path / "wheel_dist"
    uv_bin = shutil.which("uv")
    if uv_bin is not None:
        res = _run_uv_build(uv_bin, ["--wheel", "--out-dir", str(dist_dir)], REPO_ROOT)
    else:
        res = subprocess.run([sys.executable, "-m", "build", "--wheel", "--outdir", str(dist_dir)], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr

    wheels = list(dist_dir.glob("*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as zf:
        names = zf.namelist()
        ckpts = [n for n in names if n.startswith("cgback/checkpoints/") and n.endswith(".pt")]
        assert len(ckpts) == 3
        assert "cgback/__init__.py" in names
        assert "cgback/topology.py" in names
        meta_files = [n for n in names if n.endswith(".dist-info/METADATA")]
        assert len(meta_files) == 1
        meta_txt = zf.read(meta_files[0]).decode("utf-8")
        assert "Version: 1.2.0" in meta_txt
        assert "Requires-Python: >=3.10.0" in meta_txt


# ===========================================================================
# TIER 3: Cross-Feature Combinations (12 pairwise tests across F1-F6)
# ===========================================================================

def test_T3_01_F1_x_F3_cli_cif_to_cif_with_keep_and_metadata(tmp_path: Path) -> None:
    out = tmp_path / "res.cif"
    res = run_cli([str(DATA_DIR / "cg_1yiw.cif"), "-o", str(out), "-m", "S", "-k", "-v", "-d", "cpu"], cwd=tmp_path)
    assert res.returncode == 0, res.stderr
    assert (tmp_path / "res_#1-SAMPLING.cif").exists()
    assert list(tmp_path.glob("res_#2-*.cif")), "Missing #2 intermediate for .cif"
    assert list(tmp_path.glob("res_#3-*.cif")), "Missing #3 intermediate for .cif"
    assert not list(tmp_path.glob("res.cif_#*"))
    parsed = parse_cif(out)
    assert len(parsed.residues) == 71
    assert all(a.record_type == "ATOM" for a in parsed.atoms)
    assert all(abs(a.occupancy - 1.0) < 1e-4 for a in parsed.atoms)
    assert_physical_invariants(parsed, max_peptide_outlier_fraction=0.10)


def test_T3_02_F1_x_F4_cli_skip_fix_clashes_still_fixes_penetrations(tmp_path: Path) -> None:
    inp = tmp_path / "pen_gln.pdb"
    inp.write_text(make_ring_penetration_pdb("GLN"), encoding="utf-8")
    out = tmp_path / "pen_gln_out.pdb"
    res = run_cli(
        [str(inp), "-o", str(out), "-m", "S", "--fix-structure-model", "M", "--skip-sampling", "--skip-fix-structure-clashes"],
        cwd=tmp_path,
    )
    assert res.returncode == 0, res.stderr
    assert check_ring_penetrations(parse_pdb(out)) == []


def test_T3_03_F1_x_F6_cli_custom_legacy_ckpt_with_keep(tmp_path: Path) -> None:
    legacy_ckpt = _make_legacy_s_checkpoint(tmp_path / "legacy_s.pt")
    out = tmp_path / "cust.pdb"
    res = run_cli(
        [
            str(DATA_DIR / "cg_2lcn.pdb"),
            "-m", "C",
            "--custom-model-checkpoint-path", str(legacy_ckpt),
            "--custom-model-num-timesteps", "20",
            "--custom-model-num-layers", "2",
            "--custom-model-dim-hidden", "128",
            "--custom-model-cutoff", "8.0",
            "-k",
            "-o", str(out),
        ],
        cwd=tmp_path,
    )
    assert res.returncode == 0, res.stderr
    assert (tmp_path / "cust_#1-SAMPLING.pdb").exists()
    assert len(parse_pdb(out).residues) == 19


def test_T3_04_F2_x_F3_api_load_pdb_write_cif_and_reload(tmp_path: Path) -> None:
    import cgback

    lines = [
        _pdb_line(1, "CA", "ALA", "Z", 100, (0.0, 0.0, 0.0), icode=" ", element="C"),
        _pdb_line(2, "CA", "GLY", "Z", 100, (2.3, 2.0, 1.5), icode="A", element="C"),
        _pdb_line(3, "CA", "VAL", "Z", 101, (0.0, 3.0, 3.0), icode=" ", element="C"),
        "TER",
        _pdb_line(4, "FE", "HEM", "Z", 501, (20.0, 0.0, 0.0), record="HETATM", element="FE"),
        "END",
    ]
    inp = tmp_path / "round.pdb"
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    s1 = cgback.load(inp)
    out_sys = cgback.backmap(s1, model="S", seed=42)
    cif_path = tmp_path / "round.cif"
    cgback.write(out_sys, cif_path)
    s2 = cgback.load(cif_path)
    assert len(s2.residue_types) == 3
    parsed_cif = parse_cif(cif_path)
    assert [(r.chain, r.resseq, r.icode) for r in parsed_cif.residues] == [("Z", 100, " "), ("Z", 100, "A"), ("Z", 101, " ")]
    assert len(parsed_cif.hetatms) == 1 and parsed_cif.hetatms[0].resname == "HEM"


def test_T3_05_F2_x_F4_reusable_backmapper_fixing_and_clean_system(tmp_path: Path) -> None:
    import cgback

    bm = cgback.Backmapper(model="S", fix_structure_model="M", device="cpu")
    pen_pdb = tmp_path / "pen.pdb"
    pen_pdb.write_text(make_ring_penetration_pdb("PEPTIDE"), encoding="utf-8")

    fixed = bm.backmap(cgback.load(pen_pdb), skip_sampling=True, seed=42)
    fixed_path = tmp_path / "fixed.pdb"
    cgback.write(fixed, fixed_path)
    assert_physical_invariants(parse_pdb(fixed_path), max_peptide_outlier_fraction=1.0)

    clean = bm.backmap(cgback.load(DATA_DIR / "cg_2lcn.pdb"), seed=42)
    clean_path = tmp_path / "clean.pdb"
    cgback.write(clean, clean_path)
    assert_physical_invariants(parse_pdb(clean_path), max_peptide_outlier_fraction=0.20)


def test_T3_06_F2_x_F5_api_ignore_existing_with_seeds() -> None:
    import cgback

    s_in = cgback.load(DATA_DIR / "cg_ignore.pdb")
    a = cgback.backmap(s_in, model="S", ignore_existing=True, seed=7)
    b = cgback.backmap(s_in, model="S", ignore_existing=True, seed=7)
    c = cgback.backmap(s_in, model="S", ignore_existing=True, seed=8)
    assert np.allclose(a.heavy_coordinates, b.heavy_coordinates, atol=1e-6, equal_nan=True)
    assert float(np.nanmax(np.abs(a.heavy_coordinates - c.heavy_coordinates))) > 0.1
    assert float(np.nanmax(np.abs(a.heavy_coordinates - s_in.heavy_coordinates))) > 0.1


def test_T3_07_F2_x_F6_api_without_openmm_and_weights_only(tmp_path: Path) -> None:
    out_p = tmp_path / "api_no_omm.pdb"
    code = (
        "import sys; sys.modules['openmm']=None; sys.modules['openmm.app']=None; "
        "import cgback; "
        "bm = cgback.Backmapper(model='S', device='cpu'); "
        f"out = bm.backmap(cgback.load({repr(str(DATA_DIR / 'cg_2lcn.pdb'))}), seed=42); "
        f"cgback.write(out, {repr(str(out_p))})"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    assert_physical_invariants(parse_pdb(out_p), max_peptide_outlier_fraction=0.20)


def test_T3_08_F3_x_F4_hetatm_obstacle_plus_cyx_disulfide_plus_chain_break(tmp_path: Path) -> None:
    import cgback

    def _tilted_vec(vec: np.ndarray, perp_hint: np.ndarray, deg: float) -> np.ndarray:
        u = vec / np.linalg.norm(vec)
        p = perp_hint - float(np.dot(perp_hint, u)) * u
        p /= np.linalg.norm(p)
        ang = math.radians(deg)
        return math.cos(ang) * u + math.sin(ang) * p

    def _hca(idx: int) -> np.ndarray:
        return np.array([2.3 * (math.cos(idx * 1.745) - 1.0), 2.3 * math.sin(idx * 1.745), 1.5 * idx])

    ca1, ca2, ca3 = _hca(0), _hca(1), _hca(2)
    bb1 = _make_l_backbone(
        ca1,
        n_vec=np.array([0.5, -1.2, -0.8]),
        c_vec=_tilted_vec(ca2 - ca1, np.array([1.0, 0.0, 0.0]), 24.0),
    )
    cb1 = bb1["CB"]
    sg1 = cb1 + 1.81 * ((cb1 - ca1) / np.linalg.norm(cb1 - ca1))

    sg5 = sg1 + np.array([0.0, 0.0, -2.03])
    ca5 = sg5 + np.array([2.0, -1.0, -1.5])
    cb5 = sg5 + np.array([1.2, -0.5, -0.8])
    bb5 = _make_l_backbone_from_cb(ca5, cb5, c_hint=np.array([1.0, 0.0, 0.0]))
    u_c_ca5 = (ca5 - bb5["C"]) / np.linalg.norm(ca5 - bb5["C"])
    u_c_o5 = (bb5["O"] - bb5["C"]) / np.linalg.norm(bb5["O"] - bb5["C"])
    oxt_dir5 = -(u_c_ca5 + u_c_o5)
    oxt5 = bb5["C"] + 1.24 * (oxt_dir5 / np.linalg.norm(oxt_dir5))

    lines: list[str] = []
    s = 1
    for an, xyz, el in [
        ("N", bb1["N"], "N"),
        ("CA", ca1, "C"),
        ("C", bb1["C"], "C"),
        ("O", bb1["O"], "O"),
        ("CB", cb1, "C"),
        ("SG", sg1, "S"),
    ]:
        lines.append(_pdb_line(s, an, "CYX", "A", 1, xyz, element=el))
        s += 1
    lines.append(_pdb_line(s, "CA", "ALA", "A", 2, ca2, element="C"))
    s += 1
    lines.append(_pdb_line(s, "CA", "PHE", "A", 3, ca3, element="C"))
    s += 1
    # Missing-loop break (> 4.5 A) to isolated CYX A 5 (NTER|CTER, includes OXT so heavy_mask=False)
    for an, xyz, el in [
        ("N", bb5["N"], "N"),
        ("CA", ca5, "C"),
        ("C", bb5["C"], "C"),
        ("O", bb5["O"], "O"),
        ("OXT", oxt5, "O"),
        ("CB", cb5, "C"),
        ("SG", sg5, "S"),
    ]:
        lines.append(_pdb_line(s, an, "CYX", "A", 5, xyz, element=el))
        s += 1
    lines.append(_pdb_line(s, "CA", "GLY", "A", 6, ca5 + np.array([20.0, 0.0, 0.0]), element="C"))
    s += 1
    lines.append("TER")
    lines.append(_pdb_line(s, "ZN", "ZN", "Z", 901, (12.0, 12.0, 12.0), record="HETATM", element="ZN"))
    lines.append("END")

    inp = tmp_path / "combo_cyx_het.pdb"
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "combo_cyx_het_out.pdb"
    cgback.write(cgback.backmap(cgback.load(inp), model="S", seed=42), out)
    parsed = parse_pdb(out)
    assert "HG" not in parsed.residues[0].atoms
    assert "HG" not in parsed.residues[3].atoms
    assert len(parsed.hetatms) == 1
    assert_physical_invariants(parsed, include_hetatm=True, max_peptide_outlier_fraction=0.50)


def test_T3_09_F3_x_F5_multi_model_altloc_sampling_determinism(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import cgback

    lines = [
        "MODEL        1",
        _pdb_line(1, "CA", "ALA", "A", 1, (0.0, 0.0, 0.0), altloc="A", element="C"),
        _pdb_line(2, "CA", "ALA", "A", 1, (9.0, 9.0, 9.0), altloc="B", element="C"),
        _pdb_line(3, "CA", "LEU", "A", 2, (2.3, 2.0, 1.5), altloc=" ", element="C"),
        _pdb_line(4, "CA", "VAL", "A", 3, (0.0, 3.0, 3.0), altloc=" ", element="C"),
        "TER",
        "ENDMDL",
        "MODEL        2",
        _pdb_line(5, "CA", "ALA", "A", 1, (50.0, 0.0, 0.0), element="C"),
        "TER",
        "ENDMDL",
        "END",
    ]
    inp = tmp_path / "mm_alt.pdb"
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        s_in = cgback.load(inp)
    assert any("model" in r.message.lower() for r in caplog.records)

    out1 = cgback.backmap(s_in, model="S", seed=42)
    out2 = cgback.backmap(s_in, model="S", seed=42)
    assert np.allclose(out1.heavy_coordinates, out2.heavy_coordinates, atol=1e-6, equal_nan=True)
    assert len(out1.residue_types) == 3
    assert float(out1.heavy_coordinates[0, 1, 0]) < 1.0


def test_T3_10_F4_x_F5_dense_partial_fix_structure_incremental(tmp_path: Path) -> None:
    import cgback

    # Start from valid all-atom aa_2lcn.pdb, append 5 CA-only residues, and verify unaffected all-atom residues remain exact
    base_lines = [line for line in (DATA_DIR / "aa_2lcn.pdb").read_text(encoding="utf-8").splitlines() if line.startswith("ATOM")]
    # Place 5 new CA-only residues ~12 A away from 2lcn
    extra_res = []
    for i, rn in enumerate(["PHE", "ALA", "LEU", "VAL", "GLY"]):
        x = 50.0 + 2.3 * math.cos(i * 1.745)
        y = 50.0 + 2.3 * math.sin(i * 1.745)
        z = 50.0 + 1.5 * i
        extra_res.append(_pdb_line(500 + i, "CA", rn, "B", i + 1, (x, y, z), element="C"))

    inp = tmp_path / "partial_24.pdb"
    inp.write_text("\n".join(base_lines + ["TER"] + extra_res + ["TER", "END"]) + "\n", encoding="utf-8")
    s_in = cgback.load(inp)
    s_out = cgback.backmap(s_in, model="S", fix_structure_model="S", seed=42)
    out = tmp_path / "partial_24_out.pdb"
    cgback.write(s_out, out)

    parsed_out = parse_pdb(out)
    assert len(parsed_out.residues) == 24
    assert np.allclose(s_out.heavy_coordinates[:19], s_in.heavy_coordinates[:19], atol=1e-5, equal_nan=True)
    assert_physical_invariants(parsed_out, max_peptide_outlier_fraction=0.15)


def test_T3_11_F4_x_F6_fix_structure_same_vs_different_model_and_openmm_stub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _mock_openmm(monkeypatch) as tracker:
        import cgback

        monkeypatch.chdir(tmp_path)
        bm = cgback.Backmapper(model="S", fix_structure_model="S", energy_minimization=True, device="cpu")
        s_out = bm.backmap(cgback.load(DATA_DIR / "cg_2lcn.pdb"), seed=42)
        assert len(s_out.residue_types) == 19
        assert tracker["topology_created"] is True
        assert tracker["pdbx_called"] is False
        assert tracker["minimized_called"] is True


def test_T3_12_F1_x_F5_cli_timesteps_and_batch_on_cif(tmp_path: Path) -> None:
    out = tmp_path / "1yiw_n5_b16.pdb"
    res = run_cli(
        [str(DATA_DIR / "cg_1yiw.cif"), "-o", str(out), "-m", "S", "-n", "5", "-b", "16", "-d", "cpu"],
        cwd=tmp_path,
    )
    assert res.returncode == 0, res.stderr
    parsed = parse_pdb(out)
    assert len(parsed.residues) == 71
    assert check_all_finite_coords(parsed) == []
    assert check_chirality(parsed) == []


# ===========================================================================
# TIER 4: Real-World Application Scenarios (7 workloads)
# ===========================================================================

def test_T4_01_2lcn_cli_and_api_full_physical_invariants(tmp_path: Path) -> None:
    import cgback

    cli_out = tmp_path / "cli_2lcn.pdb"
    res = run_cli([str(DATA_DIR / "cg_2lcn.pdb"), "-o", str(cli_out), "-m", "M", "-s", "42", "-d", "cpu"], cwd=tmp_path)
    assert res.returncode == 0, res.stderr

    api_out = tmp_path / "api_2lcn.pdb"
    cgback.write(cgback.backmap(cgback.load(DATA_DIR / "cg_2lcn.pdb"), model="M", seed=42), api_out)

    p_cli = parse_pdb(cli_out)
    p_api = parse_pdb(api_out)
    assert len(p_cli.residues) == 19 and len(p_api.residues) == 19
    for rc, ra in zip(p_cli.residues, p_api.residues):
        assert rc.resname == ra.resname and rc.resseq == ra.resseq and rc.chain == ra.chain
        for k in rc.atoms:
            assert np.allclose(rc.atoms[k], ra.atoms[k], atol=1e-4)

    assert all(h in p_cli.residues[0].atoms for h in ("H1", "H2", "H3"))
    assert "OXT" in p_cli.residues[-1].atoms
    assert_physical_invariants(p_cli, max_peptide_outlier_fraction=0.15)


def test_T4_02_1yiw_rcsb_cif_to_cif_and_pdb_metadata_invariants(tmp_path: Path) -> None:
    import cgback

    sys_out = cgback.backmap(cgback.load(DATA_DIR / "cg_1yiw.cif"), model="M", seed=42)
    out_cif = tmp_path / "1yiw_out.cif"
    out_pdb = tmp_path / "1yiw_out.pdb"
    cgback.write(sys_out, out_cif)
    cgback.write(sys_out, out_pdb)

    pc = parse_cif(out_cif)
    pp = parse_pdb(out_pdb)
    assert len(pc.residues) == 71 and len(pp.residues) == 71
    assert all(a.record_type == "ATOM" for a in pc.atoms)
    assert all(abs(a.occupancy - 1.0) < 1e-4 for a in pc.atoms)
    assert [r.resseq for r in pc.residues] == list(range(1, 72))
    assert [r.resseq for r in pp.residues] == list(range(1, 72))

    assert_physical_invariants(pc, max_peptide_outlier_fraction=0.05)
    assert_physical_invariants(pp, max_peptide_outlier_fraction=0.05)


def test_T4_03_1a0s_large_ring_challenging_structure_fix_structure(tmp_path: Path) -> None:
    out = tmp_path / "1a0s_m_out.pdb"
    res = run_cli(
        [str(DATA_DIR / "cg_1a0s.pdb"), "-o", str(out), "-m", "M", "-s", "42", "-v"],
        cwd=tmp_path,
        timeout=300.0,
    )
    assert res.returncode == 0, res.stderr
    parsed = parse_pdb(out)
    assert len(parsed.residues) == 413
    assert [r.chain for r in parsed.residues] == ["P"] * 413
    assert [r.resseq for r in parsed.residues] == list(range(71, 484))
    assert_physical_invariants(parsed, max_peptide_outlier_fraction=0.05)


def test_T4_04_partial_his_ignore_existing_preservation_workload(tmp_path: Path) -> None:
    import cgback

    # 1) cg_partial.pdb
    out_part = tmp_path / "part.pdb"
    cgback.write(cgback.backmap(cgback.load(DATA_DIR / "cg_partial.pdb"), model="M", seed=42), out_part)
    p_part = parse_pdb(out_part)
    p_part_in = parse_pdb(DATA_DIR / "cg_partial.pdb")
    for k, v in p_part_in.residues[0].atoms.items():
        assert np.allclose(p_part.residues[0].atoms[k], v, atol=1e-3)
    for k, v in p_part_in.residues[1].atoms.items():
        assert np.allclose(p_part.residues[1].atoms[k], v, atol=1e-3)
    assert_physical_invariants(p_part, max_peptide_outlier_fraction=0.5)

    # 2) cg_his.pdb
    out_his = tmp_path / "his.pdb"
    cgback.write(cgback.backmap(cgback.load(DATA_DIR / "cg_his.pdb"), model="M", seed=42), out_his)
    p_his = parse_pdb(out_his)
    assert "HD1" in p_his.residues[0].atoms and "HE2" not in p_his.residues[0].atoms
    assert "HD1" in p_his.residues[1].atoms and "HE2" not in p_his.residues[1].atoms
    assert "HE2" in p_his.residues[2].atoms and "HD1" not in p_his.residues[2].atoms
    assert "HD1" in p_his.residues[3].atoms and "HE2" in p_his.residues[3].atoms
    assert_physical_invariants(p_his, max_peptide_outlier_fraction=0.35)

    # 3) cg_ignore.pdb without vs with ignore_existing
    s_ig_in = cgback.load(DATA_DIR / "cg_ignore.pdb")
    s_ig_keep = cgback.backmap(s_ig_in, model="M", seed=42, ignore_existing=False)
    s_ig_new = cgback.backmap(s_ig_in, model="M", seed=42, ignore_existing=True)
    assert np.allclose(s_ig_keep.heavy_coordinates, s_ig_in.heavy_coordinates, atol=1e-5, equal_nan=True)
    assert float(np.nanmax(np.abs(s_ig_new.heavy_coordinates - s_ig_in.heavy_coordinates))) > 0.1
    out_ig = tmp_path / "ig_new.pdb"
    cgback.write(s_ig_new, out_ig)
    assert_physical_invariants(parse_pdb(out_ig), max_peptide_outlier_fraction=0.15)


def test_T4_05_synthetic_complex_cryst1_hetatm_icodes_altlocs_cyx_loop_break(tmp_path: Path) -> None:
    import cgback

    def _tilted_vec(vec: np.ndarray, perp_hint: np.ndarray, deg: float) -> np.ndarray:
        u = vec / np.linalg.norm(vec)
        p = perp_hint - float(np.dot(perp_hint, u)) * u
        p /= np.linalg.norm(p)
        ang = math.radians(deg)
        return math.cos(ang) * u + math.sin(ang) * p

    cryst = "CRYST1   60.000   60.000   60.000  90.00  90.00  90.00 P 1           1"
    lines = [cryst]
    s = 1
    # Chain H: 100, 100A, 100B, 101, 102(CYS disulfide), 103..104 + >15 A break -> 120..122
    h_spec = [
        ("PHE", 100, " "),
        ("ILE", 100, "A"),
        ("THR", 100, "B"),
        ("GLN", 101, " "),
        ("CYS", 102, " "),
        ("ALA", 103, " "),
        ("LEU", 104, " "),
    ]
    h_cas = [
        np.array([2.3 * math.cos(i * 1.745), 2.3 * math.sin(i * 1.745), 1.5 * i])
        for i in range(len(h_spec))
    ]
    h102_ca = h_cas[4]
    rad_out = np.array([h102_ca[0], h102_ca[1], 0.0])
    bb_h102 = _make_l_backbone(
        h102_ca,
        n_vec=_tilted_vec(h_cas[3] - h102_ca, rad_out, 20.0),
        c_vec=_tilted_vec(h_cas[5] - h102_ca, rad_out, 20.0),
    )
    h102_sg = bb_h102["CB"] + 1.81 * ((bb_h102["CB"] - h102_ca) / np.linalg.norm(bb_h102["CB"] - h102_ca))

    for i, (rn, rnum, ic) in enumerate(h_spec):
        if rnum == 102:
            for an, xyz, el in [
                ("N", bb_h102["N"], "N"),
                ("CA", h102_ca, "C"),
                ("C", bb_h102["C"], "C"),
                ("O", bb_h102["O"], "O"),
                ("CB", bb_h102["CB"], "C"),
                ("SG", h102_sg, "S"),
            ]:
                lines.append(_pdb_line(s, an, rn, "H", rnum, xyz, icode=ic, element=el))
                s += 1
        else:
            lines.append(_pdb_line(s, "CA", rn, "H", rnum, h_cas[i], icode=ic, element="C"))
            s += 1

    # Missing-loop break (+18 A in x)
    for j, rn in enumerate(["VAL", "SER", "GLY"]):
        x = 20.0 + 2.3 * math.cos(j * 1.745)
        y = 2.3 * math.sin(j * 1.745)
        z = 1.5 * j
        lines.append(_pdb_line(s, "CA", rn, "H", 120 + j, (x, y, z), element="C"))
        s += 1
    lines.append("TER")

    # Single-residue Chain L
    lines.append(_pdb_line(s, "CA", "PRO", "L", 1, (0.0, 25.0, 0.0), element="C"))
    s += 1
    lines.append("TER")

    # Chain M with CYS M 2 forming disulfide (SG-SG = 2.03 A) with CYS H 102 + altloc A/B on ALA M 3
    out_dir = (h102_sg - h102_ca) / np.linalg.norm(h102_sg - h102_ca)
    m_sg_target = h102_sg + 2.03 * out_dir
    m_bb_local = _make_l_backbone(
        np.zeros(3),
        n_vec=np.array([0.0, 0.8, -0.6]),
        c_vec=np.array([0.0, -0.8, -0.6]),
    )
    m_sg_local = m_bb_local["CB"] + 1.81 * (m_bb_local["CB"] / np.linalg.norm(m_bb_local["CB"]))
    shift_m = m_sg_target - m_sg_local
    m_ca2 = shift_m
    m_bb2 = {k: v + shift_m for k, v in m_bb_local.items()}
    m_sg = m_sg_local + shift_m
    m_ca1 = m_ca2 + 3.83 * _tilted_vec(m_bb2["N"] - m_ca2, np.array([1.0, 0.0, 0.0]), 18.0)
    m_ca3 = m_ca2 + 3.83 * _tilted_vec(m_bb2["C"] - m_ca2, np.array([-1.0, 0.0, 0.0]), 18.0)

    lines.append(_pdb_line(s, "CA", "ALA", "M", 1, m_ca1, element="C"))
    s += 1
    for an, xyz, el in [
        ("N", m_bb2["N"], "N"),
        ("CA", m_ca2, "C"),
        ("C", m_bb2["C"], "C"),
        ("O", m_bb2["O"], "O"),
        ("CB", m_bb2["CB"], "C"),
        ("SG", m_sg, "S"),
    ]:
        lines.append(_pdb_line(s, an, "CYS", "M", 2, xyz, element=el))
        s += 1
    lines.append(_pdb_line(s, "CA", "ALA", "M", 3, m_ca3, altloc="A", element="C"))
    s += 1
    lines.append(_pdb_line(s, "CA", "ALA", "M", 3, m_ca3 + np.array([5.0, 0.0, 0.0]), altloc="B", element="C"))
    s += 1
    lines.append("TER")

    # HETATM ligand and water
    lines.append(_pdb_line(s, "PA", "ATP", "Z", 501, (-15.0, -15.0, 0.0), record="HETATM", element="P"))
    s += 1
    lines.append(_pdb_line(s, "O", "HOH", "Z", 601, (-18.0, -15.0, 0.0), record="HETATM", element="O"))
    lines.append("END")

    inp = tmp_path / "complex.pdb"
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")

    bm = cgback.Backmapper(model="M", fix_structure_model="M", device="cpu")
    sys_out = bm.backmap(cgback.load(inp), seed=42)
    out_pdb = tmp_path / "complex_out.pdb"
    out_cif = tmp_path / "complex_out.cif"
    cgback.write(sys_out, out_pdb)
    cgback.write(sys_out, out_cif)

    pp = parse_pdb(out_pdb)
    pc = parse_cif(out_cif)
    assert len(pp.cryst1) == 1
    assert len(pp.residues) == 14 and len(pc.residues) == 14
    assert len(pp.hetatms) == 2 and len(pc.hetatms) == 2
    assert [(r.chain, r.resseq, r.icode) for r in pp.residues[:4]] == [
        ("H", 100, " "),
        ("H", 100, "A"),
        ("H", 100, "B"),
        ("H", 101, " "),
    ]
    cys_h102 = [r for r in pp.residues if r.chain == "H" and r.resseq == 102][0]
    cys_m2 = [r for r in pp.residues if r.chain == "M" and r.resseq == 2][0]
    assert "HG" not in cys_h102.atoms and "HG" not in cys_m2.atoms
    assert_physical_invariants(pp, include_hetatm=True, max_peptide_outlier_fraction=0.30)
    assert_physical_invariants(pc, include_hetatm=True, max_peptide_outlier_fraction=0.30)


def test_T4_06_multi_model_nmr_pdb_with_keep_and_reusable_batch_api(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import cgback

    res_seq = ["ALA", "LEU", "VAL", "PHE", "GLY", "SER", "THR", "ILE", "GLN", "ALA"]
    models_text: list[str] = []
    for m in (1, 2, 3):
        shift = (m - 1) * 50.0
        models_text.append(f"MODEL        {m}")
        for idx, rn in enumerate(res_seq):
            x = shift + 2.3 * math.cos(idx * 1.745)
            y = 2.3 * math.sin(idx * 1.745)
            z = 1.5 * idx
            models_text.append(_pdb_line(idx + 1, "CA", rn, "A", idx + 1, (x, y, z), element="C"))
        models_text.extend(["TER", "ENDMDL"])
    models_text.append("END")
    nmr_pdb = tmp_path / "nmr.pdb"
    nmr_pdb.write_text("\n".join(models_text) + "\n", encoding="utf-8")

    cli_out = tmp_path / "nmr_out.pdb"
    res = run_cli([str(nmr_pdb), "-o", str(cli_out), "-m", "S", "-k", "-s", "42", "-v"], cwd=tmp_path)
    assert res.returncode == 0, res.stderr
    assert "model" in (res.stdout + res.stderr).lower()
    assert (tmp_path / "nmr_out_#1-SAMPLING.pdb").exists()
    assert list(tmp_path.glob("nmr_out_#2-*.pdb")), "Missing #2 intermediate for nmr_out.pdb"
    assert list(tmp_path.glob("nmr_out_#3-*.pdb")), "Missing #3 intermediate for nmr_out.pdb"
    assert not list(tmp_path.glob("nmr_out.pdb_#*"))

    p_cli = parse_pdb(cli_out)
    assert p_cli.num_models <= 1
    assert len(p_cli.residues) == 10

    with caplog.at_level(logging.WARNING):
        s_nmr = cgback.load(nmr_pdb)
    assert any("model" in r.message.lower() for r in caplog.records)
    s_2lcn = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    s_part = cgback.load(DATA_DIR / "cg_partial.pdb")
    snapshots = [s_nmr.heavy_coordinates.copy(), s_2lcn.heavy_coordinates.copy(), s_part.heavy_coordinates.copy()]

    bm = cgback.Backmapper(model="S", fix_structure_model="M", device="cpu")
    out_nmr = bm.backmap(s_nmr, seed=42)
    out_2lcn = bm.backmap(s_2lcn, seed=42)
    out_part = bm.backmap(s_part, seed=42)

    assert np.allclose(s_nmr.heavy_coordinates, snapshots[0], equal_nan=True)
    assert np.allclose(s_2lcn.heavy_coordinates, snapshots[1], equal_nan=True)
    assert np.allclose(s_part.heavy_coordinates, snapshots[2], equal_nan=True)

    api_nmr_pdb = tmp_path / "api_nmr.pdb"
    api_2lcn_pdb = tmp_path / "api_2lcn.pdb"
    api_part_pdb = tmp_path / "api_part.pdb"
    cgback.write(out_nmr, api_nmr_pdb)
    cgback.write(out_2lcn, api_2lcn_pdb)
    cgback.write(out_part, api_part_pdb)

    p_api_nmr = parse_pdb(api_nmr_pdb)
    for rc, ra in zip(p_cli.residues, p_api_nmr.residues):
        for k in rc.atoms:
            assert np.allclose(rc.atoms[k], ra.atoms[k], atol=1e-4)

    assert_physical_invariants(p_api_nmr, max_peptide_outlier_fraction=0.25)
    assert_physical_invariants(parse_pdb(api_2lcn_pdb), max_peptide_outlier_fraction=0.20)
    assert_physical_invariants(parse_pdb(api_part_pdb), max_peptide_outlier_fraction=0.5)


def test_T4_07_packaged_cli_cross_format_roundtrip_without_openmm(tmp_path: Path) -> None:
    step1_cif = tmp_path / "step1.cif"
    step2_pdb = tmp_path / "step2.pdb"

    code = (
        "import sys; sys.modules['openmm']=None; sys.modules['openmm.app']=None; "
        "from cgback.backmapper_app import main\n"
        "def run_main(argv):\n"
        "    sys.argv = argv\n"
        "    try:\n"
        "        main()\n"
        "    except SystemExit as e:\n"
        "        assert e.code in (0, None)\n"
        f"run_main(['cgback', {repr(str(DATA_DIR / 'cg_2lcn.pdb'))}, '-m', 'M', '-s', '42', '-o', {repr(str(step1_cif))}])\n"
        f"run_main(['cgback', {repr(str(step1_cif))}, '-m', 'M', '-s', '42', '-i', '-o', {repr(str(step2_pdb))}])\n"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, res.stderr

    p_cif = parse_cif(step1_cif)
    p_pdb = parse_pdb(step2_pdb)
    assert len(p_cif.residues) == 19 and len(p_pdb.residues) == 19
    assert all(a.record_type == "ATOM" for a in p_cif.atoms)
    assert all(abs(a.occupancy - 1.0) < 1e-4 for a in p_cif.atoms)
    assert_physical_invariants(p_cif, max_peptide_outlier_fraction=0.15)
    assert_physical_invariants(p_pdb, max_peptide_outlier_fraction=0.15)
