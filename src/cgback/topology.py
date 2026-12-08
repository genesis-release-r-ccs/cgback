"""Single source of truth for CGBack residue, atom, bond, ring, chirality, and box topology."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Final

import numpy as np
from numpy.typing import NDArray

from cgback.system import System

if TYPE_CHECKING:
    from scipy.spatial import cKDTree

NUM_HEAVY_SLOTS: Final[int] = 15
NUM_HYDROGEN_SLOTS: Final[int] = 16

# Define residue types (canonical alphabetical 3-letter order)
RESIDUE_TYPE_ENCODER: OrderedDict[str, int] = OrderedDict([
    ("ALA", 0),
    ("ARG", 1),
    ("ASN", 2),
    ("ASP", 3),
    ("CYS", 4),
    ("GLN", 5),
    ("GLU", 6),
    ("GLY", 7),
    ("HIS", 8),
    ("ILE", 9),
    ("LEU", 10),
    ("LYS", 11),
    ("MET", 12),
    ("PHE", 13),
    ("PRO", 14),
    ("SER", 15),
    ("THR", 16),
    ("TRP", 17),
    ("TYR", 18),
    ("VAL", 19),
])
RESIDUE_TYPE_DECODER: list[str] = list(RESIDUE_TYPE_ENCODER.keys())

# Define backbone types
BACKBONE_ATOM_TYPE_ENCODER: OrderedDict[str, int] = OrderedDict([
    ("N", 0),
    ("CA", 1),
    ("C", 2),
    ("O", 3),
    ("OXT", 4),
])
BACKBONE_ATOM_TYPE_DECODER: list[str] = list(BACKBONE_ATOM_TYPE_ENCODER.keys())

# Define heavy atom types (slots 0..4 match BACKBONE_ATOM_TYPE_ENCODER; 5..14 are sidechain)
HEAVY_ATOM_TYPE_ENCODER: OrderedDict[str, OrderedDict[str, int]] = OrderedDict([
    ("ALA", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5)])),
    ("ARG", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("CG", 6), ("CD", 7), ("NE", 8), ("CZ", 9), ("NH1", 10), ("NH2", 11)])),
    ("ASN", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("CG", 6), ("OD1", 7), ("ND2", 8)])),
    ("ASP", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("CG", 6), ("OD1", 7), ("OD2", 8)])),
    ("CYS", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("SG", 6)])),
    ("GLN", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("CG", 6), ("CD", 7), ("OE1", 8), ("NE2", 9)])),
    ("GLU", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("CG", 6), ("CD", 7), ("OE1", 8), ("OE2", 9)])),
    ("GLY", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4)])),
    ("HIS", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("CG", 6), ("ND1", 7), ("CE1", 8), ("NE2", 9), ("CD2", 10)])),
    ("ILE", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("CG1", 6), ("CD1", 7), ("CG2", 8)])),
    ("LEU", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("CG", 6), ("CD1", 7), ("CD2", 8)])),
    ("LYS", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("CG", 6), ("CD", 7), ("CE", 8), ("NZ", 9)])),
    ("MET", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("CG", 6), ("SD", 7), ("CE", 8)])),
    ("PHE", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("CG", 6), ("CD1", 7), ("CE1", 8), ("CZ", 9), ("CE2", 10), ("CD2", 11)])),
    ("PRO", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("CG", 6), ("CD", 7)])),
    ("SER", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("OG", 6)])),
    ("THR", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("OG1", 6), ("CG2", 7)])),
    ("TRP", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("CG", 6), ("CD1", 7), ("NE1", 8), ("CE2", 9), ("CZ2", 10), ("CH2", 11), ("CZ3", 12), ("CE3", 13), ("CD2", 14)])),
    ("TYR", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("CG", 6), ("CD1", 7), ("CE1", 8), ("CZ", 9), ("OH", 10), ("CE2", 11), ("CD2", 12)])),
    ("VAL", OrderedDict([("N", 0), ("CA", 1), ("C", 2), ("O", 3), ("OXT", 4), ("CB", 5), ("CG1", 6), ("CG2", 7)])),
])
HEAVY_ATOM_TYPE_DECODER: list[list[str]] = [
    list(val_dict.keys()) for val_dict in HEAVY_ATOM_TYPE_ENCODER.values()
]

# Define hydrogen atom types (up to 16 slots: 0..15)
HYDROGEN_ATOM_TYPE_ENCODER: OrderedDict[str, OrderedDict[str, int]] = OrderedDict([
    ("ALA", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB1", 5), ("HB2", 6), ("HB3", 7)])),
    ("ARG", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6), ("HG2", 7), ("HG3", 8), ("HD2", 9), ("HD3", 10), ("HE", 11), ("HH11", 12), ("HH12", 13), ("HH21", 14), ("HH22", 15)])),
    ("ASN", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6), ("HD21", 7), ("HD22", 8)])),
    ("ASP", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6), ("HD2", 7)])),
    ("CYS", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6), ("HG", 7)])),
    ("GLN", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6), ("HG2", 7), ("HG3", 8), ("HE21", 9), ("HE22", 10)])),
    ("GLU", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6), ("HG2", 7), ("HG3", 8), ("HE2", 9)])),
    ("GLY", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA2", 4), ("HA3", 5)])),
    ("HIS", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6), ("HD1", 7), ("HE1", 8), ("HD2", 9), ("HE2", 10)])),
    ("ILE", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB", 5), ("HG12", 6), ("HG13", 7), ("HG21", 8), ("HG22", 9), ("HG23", 10), ("HD11", 11), ("HD12", 12), ("HD13", 13)])),
    ("LEU", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6), ("HG", 7), ("HD11", 8), ("HD12", 9), ("HD13", 10), ("HD21", 11), ("HD22", 12), ("HD23", 13)])),
    ("LYS", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6), ("HG2", 7), ("HG3", 8), ("HD2", 9), ("HD3", 10), ("HE2", 11), ("HE3", 12), ("HZ1", 13), ("HZ2", 14), ("HZ3", 15)])),
    ("MET", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6), ("HG2", 7), ("HG3", 8), ("HE1", 9), ("HE2", 10), ("HE3", 11)])),
    ("PHE", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6), ("HD1", 7), ("HD2", 8), ("HE1", 9), ("HE2", 10), ("HZ", 11)])),
    ("PRO", OrderedDict([("H1", 0), ("H2", 1), ("HA", 2), ("HB2", 3), ("HB3", 4), ("HG2", 5), ("HG3", 6), ("HD2", 7), ("HD3", 8)])),
    ("SER", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6), ("HG", 7)])),
    ("THR", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB", 5), ("HG1", 6), ("HG21", 7), ("HG22", 8), ("HG23", 9)])),
    ("TRP", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6), ("HD1", 7), ("HE1", 8), ("HE3", 9), ("HZ2", 10), ("HZ3", 11), ("HH2", 12)])),
    ("TYR", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6), ("HD1", 7), ("HD2", 8), ("HE1", 9), ("HE2", 10), ("HH", 11)])),
    ("VAL", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB", 5), ("HG11", 6), ("HG12", 7), ("HG13", 8), ("HG21", 9), ("HG22", 10), ("HG23", 11)])),
])
HYDROGEN_ATOM_TYPE_DECODER: list[list[str]] = [
    list(val_dict.keys()) for val_dict in HYDROGEN_ATOM_TYPE_ENCODER.values()
]

# Define location bitmask constants
LOC_TYPE_ENCODER: OrderedDict[str, int] = OrderedDict([
    ("NTER", 0b01),
    ("CTER", 0b10),
    ("MIDDLE", 0b00),
])
LOC_TYPE_DECODER: list[str] = list(LOC_TYPE_ENCODER.keys())

# Define 1-letter <-> 3-letter residue code mappings
RESIDUE_TYPE_123: OrderedDict[str, str] = OrderedDict([
    ("A", "ALA"),
    ("R", "ARG"),
    ("N", "ASN"),
    ("D", "ASP"),
    ("C", "CYS"),
    ("Q", "GLN"),
    ("E", "GLU"),
    ("G", "GLY"),
    ("H", "HIS"),
    ("I", "ILE"),
    ("L", "LEU"),
    ("K", "LYS"),
    ("M", "MET"),
    ("F", "PHE"),
    ("P", "PRO"),
    ("S", "SER"),
    ("T", "THR"),
    ("W", "TRP"),
    ("Y", "TYR"),
    ("V", "VAL"),
])
RESIDUE_TYPE_321: OrderedDict[str, str] = OrderedDict(
    (res3, res1) for res1, res3 in RESIDUE_TYPE_123.items()
)

# 60-dim dataset 1-letter encodings (derived consistently from HEAVY_ATOM_TYPE_ENCODER)
ATOM_NAME_DICT: dict[str, list[str]] = {
    res1: [
        *HEAVY_ATOM_TYPE_ENCODER[res3].keys(),
        *(["PAD"] * (NUM_HEAVY_SLOTS - len(HEAVY_ATOM_TYPE_ENCODER[res3]))),
    ]
    for res1, res3 in RESIDUE_TYPE_123.items()
}

RESIDUE_ONE_TO_NUM_ATOMS: dict[str, int] = {
    res1: sum(atom != "PAD" for atom in atoms)
    for res1, atoms in ATOM_NAME_DICT.items()
}


class Connectivity(Enum):
    N_TERMINAL = 0
    CENTRAL = 1
    C_TERMINAL = 2
    DISCONNECTED = 3


ATOM_NAME_LIST: list[str] = sorted(
    set.union(*(set(names) for names in ATOM_NAME_DICT.values())) - {"OXT", "PAD"}
)
ATOM_ENCODER: dict[str, int] = {name: idx for idx, name in enumerate(ATOM_NAME_LIST)}
ATOM_DECODER: dict[int, str] = dict(enumerate(ATOM_NAME_LIST))

RESIDUE_NAME_LIST: list[str] = sorted(ATOM_NAME_DICT.keys())
RESIDUE_ENCODER: dict[str, int] = {name: idx for idx, name in enumerate(RESIDUE_NAME_LIST)}
RESIDUE_DECODER: dict[int, str] = dict(enumerate(RESIDUE_NAME_LIST))

CONNECTIVITY_ENCODER: dict[str, int] = {
    "n_terminal": 0,
    "central": 1,
    "c_terminal": 2,
    "disconnected": 3,
}
CONNECTIVITY_DECODER: dict[int, str] = {
    0: "n_terminal",
    1: "central",
    2: "c_terminal",
    3: "disconnected",
}

# Canonical protonation state tags preserved when aliasing residue names
PROTONATION_ALIAS_MAP: dict[str, str] = {
    "HSD": "HID",
    "HID": "HID",
    "HISD": "HID",
    "HSE": "HIE",
    "HIE": "HIE",
    "HISE": "HIE",
    "HSP": "HIP",
    "HIP": "HIP",
    "HISH": "HIP",
    "CYX": "CYX",
    "CYS2": "CYX",
    "CYM": "CYM",
    "ASH": "ASH",
    "ASPP": "ASH",
    "GLH": "GLH",
    "GLUP": "GLH",
    "LYN": "LYN",
    "LSN": "LYN",
}
PROTONATION_OUTPUT_NAMES: frozenset[str] = frozenset(PROTONATION_ALIAS_MAP.values())

_PROT_TO_CANON: dict[str, str] = {
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",
    "CYX": "CYS",
    "CYM": "CYS",
    "ASH": "ASP",
    "GLH": "GLU",
    "LYN": "LYS",
}

# Alternative residue and atom names (CHARMM/AMBER/GROMACS/RCSB variants)
ALTERNATIVE_RESIDUE_NAME: OrderedDict[str, str] = OrderedDict(
    [(k, _PROT_TO_CANON[v]) for k, v in PROTONATION_ALIAS_MAP.items()] + [("MSE", "MET")]
)

ALTERNATIVE_HEAVY_ATOM_NAME: OrderedDict[str, OrderedDict[str, str]] = OrderedDict(
    (
        res_name,
        OrderedDict(
            [("OT1", "O"), ("OT2", "OXT"), ("OC1", "O"), ("OC2", "OXT")]
            + ([("CD", "CD1")] if res_name == "ILE" else [])
            + ([("SE", "SD")] if res_name == "MET" else [])
        ),
    )
    for res_name in RESIDUE_TYPE_DECODER
)

ALTERNATIVE_HYDROGEN_ATOM_NAME: OrderedDict[str, OrderedDict[str, str]] = OrderedDict([
    ("ALA", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3")])),
    ("ARG", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3"), ("HG1", "HG3"), ("HD1", "HD3")])),
    ("ASN", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3")])),
    ("ASP", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3")])),
    ("CYS", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3"), ("HG1", "HG")])),
    ("GLN", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3"), ("HG1", "HG3")])),
    ("GLU", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3"), ("HG1", "HG3")])),
    ("GLY", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HA1", "HA3")])),
    ("HIS", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3")])),
    ("ILE", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HG11", "HG13"), ("HD1", "HD11"), ("HD2", "HD12"), ("HD3", "HD13")])),
    ("LEU", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3")])),
    ("LYS", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3"), ("HG1", "HG3"), ("HD1", "HD3"), ("HE1", "HE3")])),
    ("MET", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3"), ("HG1", "HG3")])),
    ("PHE", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3")])),
    ("PRO", OrderedDict([("HT1", "H1"), ("HT2", "H2"), ("HN1", "H1"), ("HN2", "H2"), ("H3", "H1"), ("HB1", "HB3"), ("HG1", "HG3"), ("HD1", "HD3")])),
    ("SER", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3"), ("HG1", "HG")])),
    ("THR", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3")])),
    ("TRP", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3")])),
    ("TYR", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3")])),
    ("VAL", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3")])),
])


def normalize_hydrogen_atom_name(res_name: str, raw_name: str) -> str:
    """Normalize PDB v2.3 digit-prefixed, deuterium, CHARMM, and AMBER hydrogen names."""
    name = raw_name.strip().upper()
    if not name:
        return name

    # Convert deuterium prefix (e.g. D -> H, DA -> HA, 1DB -> HB1)
    if len(name) >= 2 and name[0].isdigit() and name[1] in ("H", "D"):
        # Rotate leading digit to trailing position: 1HB -> HB1, 1HD1 -> HD11, 2H -> H2
        core = "H" + name[2:] if name[1] == "D" else name[1:]
        name = core + name[0]
    elif name[0] == "D":
        candidate = "H" + name[1:]
        if (
            candidate in HYDROGEN_ATOM_TYPE_ENCODER[res_name]
            or candidate in ALTERNATIVE_HYDROGEN_ATOM_NAME[res_name]
        ):
            name = candidate

    return ALTERNATIVE_HYDROGEN_ATOM_NAME[res_name].get(name, name)


# Covalent bond tables (heavy-heavy and heavy-hydrogen)
_SIDECHAIN_HEAVY_BONDS: dict[str, str] = {
    "ALA": "CA-CB",
    "ARG": "CA-CB CB-CG CG-CD CD-NE NE-CZ CZ-NH1 CZ-NH2",
    "ASN": "CA-CB CB-CG CG-OD1 CG-ND2",
    "ASP": "CA-CB CB-CG CG-OD1 CG-OD2",
    "CYS": "CA-CB CB-SG",
    "GLN": "CA-CB CB-CG CG-CD CD-OE1 CD-NE2",
    "GLU": "CA-CB CB-CG CG-CD CD-OE1 CD-OE2",
    "GLY": "",
    "HIS": "CA-CB CB-CG CG-ND1 ND1-CE1 CE1-NE2 NE2-CD2 CD2-CG",
    "ILE": "CA-CB CB-CG1 CB-CG2 CG1-CD1",
    "LEU": "CA-CB CB-CG CG-CD1 CG-CD2",
    "LYS": "CA-CB CB-CG CG-CD CD-CE CE-NZ",
    "MET": "CA-CB CB-CG CG-SD SD-CE",
    "PHE": "CA-CB CB-CG CG-CD1 CD1-CE1 CE1-CZ CZ-CE2 CE2-CD2 CD2-CG",
    "PRO": "CA-CB CB-CG CG-CD CD-N",
    "SER": "CA-CB CB-OG",
    "THR": "CA-CB CB-OG1 CB-CG2",
    "TRP": "CA-CB CB-CG CG-CD2 CD2-CE3 CE3-CZ3 CZ3-CH2 CH2-CZ2 CZ2-CE2 CE2-CD2 CE2-NE1 NE1-CD1 CD1-CG",
    "TYR": "CA-CB CB-CG CG-CD1 CD1-CE1 CE1-CZ CZ-OH CZ-CE2 CE2-CD2 CD2-CG",
    "VAL": "CA-CB CB-CG1 CB-CG2",
}


def _build_heavy_heavy_bond_names() -> dict[str, list[list[str]]]:
    backbone = (("N", "CA"), ("CA", "C"), ("C", "O"))
    return {
        res: [
            *[list(b) for b in backbone],
            *[pair.split("-") for pair in spec.split()],
            ["OXT", "C"],
        ]
        for res, spec in _SIDECHAIN_HEAVY_BONDS.items()
    }


RESIDUE_HEAVY_HEAVY_BOND_NAMES: dict[str, list[list[str]]] = _build_heavy_heavy_bond_names()

RESIDUE_HEAVY_HEAVY_BOND_INDEXES: dict[str, list[list[int]]] = {
    res_name: [
        [HEAVY_ATOM_TYPE_ENCODER[res_name][atom1], HEAVY_ATOM_TYPE_ENCODER[res_name][atom2]]
        for atom1, atom2 in bonds
    ]
    for res_name, bonds in RESIDUE_HEAVY_HEAVY_BOND_NAMES.items()
}

_SIDECHAIN_HYDROGEN_BONDS: dict[str, str] = {
    "ALA": "CB:HB1,HB2,HB3",
    "ARG": "CB:HB2,HB3 CG:HG2,HG3 CD:HD2,HD3 NE:HE NH1:HH11,HH12 NH2:HH21,HH22",
    "ASN": "CB:HB2,HB3 ND2:HD21,HD22",
    "ASP": "CB:HB2,HB3 OD2:HD2",
    "CYS": "CB:HB2,HB3 SG:HG",
    "GLN": "CB:HB2,HB3 CG:HG2,HG3 NE2:HE21,HE22",
    "GLU": "CB:HB2,HB3 CG:HG2,HG3 OE2:HE2",
    "GLY": "",
    "HIS": "CB:HB2,HB3 ND1:HD1 CE1:HE1 CD2:HD2 NE2:HE2",
    "ILE": "CB:HB CG1:HG12,HG13 CD1:HD11,HD12,HD13 CG2:HG21,HG22,HG23",
    "LEU": "CB:HB2,HB3 CG:HG CD1:HD11,HD12,HD13 CD2:HD21,HD22,HD23",
    "LYS": "CB:HB2,HB3 CG:HG2,HG3 CD:HD2,HD3 CE:HE2,HE3 NZ:HZ1,HZ2,HZ3",
    "MET": "CB:HB2,HB3 CG:HG2,HG3 CE:HE1,HE2,HE3",
    "PHE": "CB:HB2,HB3 CD1:HD1 CE1:HE1 CD2:HD2 CE2:HE2 CZ:HZ",
    "PRO": "CB:HB2,HB3 CG:HG2,HG3 CD:HD2,HD3",
    "SER": "CB:HB2,HB3 OG:HG",
    "THR": "CB:HB OG1:HG1 CG2:HG21,HG22,HG23",
    "TRP": "CB:HB2,HB3 CD1:HD1 NE1:HE1 CZ2:HZ2 CH2:HH2 CZ3:HZ3 CE3:HE3",
    "TYR": "CB:HB2,HB3 CD1:HD1 CE1:HE1 CD2:HD2 CE2:HE2 OH:HH",
    "VAL": "CB:HB CG1:HG11,HG12,HG13 CG2:HG21,HG22,HG23",
}


def _build_heavy_hydrogen_bond_names() -> dict[str, list[list[str]]]:
    out: dict[str, list[list[str]]] = {}
    for res, spec in _SIDECHAIN_HYDROGEN_BONDS.items():
        if res == "PRO":
            bonds = [["N", "H1"], ["N", "H2"], ["CA", "HA"]]
        elif res == "GLY":
            bonds = [["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"], ["CA", "HA2"], ["CA", "HA3"]]
        else:
            bonds = [["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"], ["CA", "HA"]]
        for group in spec.split():
            heavy, hs = group.split(":")
            for h in hs.split(","):
                bonds.append([heavy, h])
        out[res] = bonds
    return out


RESIDUE_HEAVY_HYDROGEN_BOND_NAMES: dict[str, list[list[str]]] = _build_heavy_hydrogen_bond_names()

RESIDUE_HEAVY_HYDROGEN_BOND_INDEXES: dict[str, list[list[int]]] = {
    res_name: [
        [HEAVY_ATOM_TYPE_ENCODER[res_name][atom1], HYDROGEN_ATOM_TYPE_ENCODER[res_name][atom2]]
        for atom1, atom2 in bonds
    ]
    for res_name, bonds in RESIDUE_HEAVY_HYDROGEN_BOND_NAMES.items()
}

# Compatibility aliases matching legacy penetration.py names
RESIDUE_HEAVY_HEAVY_BOND_ATOM_NAMES = RESIDUE_HEAVY_HEAVY_BOND_NAMES
RESIDUE_HEAVY_HEAVY_BOND_ATOM_INDEXES = RESIDUE_HEAVY_HEAVY_BOND_INDEXES
RESIDUE_HEAVY_HYDROGEN_BOND_ATOM_NAMES = RESIDUE_HEAVY_HYDROGEN_BOND_NAMES
RESIDUE_HEAVY_HYDROGEN_BOND_ATOM_INDEXES = RESIDUE_HEAVY_HYDROGEN_BOND_INDEXES


def _build_intra_bonded_masks() -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
    """Build 1-2 & 1-3 intra-residue bonded exclusion masks (graph distance <= 2)."""
    n_res = len(RESIDUE_TYPE_DECODER)
    total = NUM_HEAVY_SLOTS + NUM_HYDROGEN_SLOTS
    hh = np.zeros((n_res, NUM_HEAVY_SLOTS, NUM_HEAVY_SLOTS), dtype=bool)
    hy = np.zeros((n_res, NUM_HEAVY_SLOTS, NUM_HYDROGEN_SLOTS), dtype=bool)
    yy = np.zeros((n_res, NUM_HYDROGEN_SLOTS, NUM_HYDROGEN_SLOTS), dtype=bool)

    for r_idx, res_name in enumerate(RESIDUE_TYPE_DECODER):
        adj = np.zeros((total, total), dtype=bool)
        np.fill_diagonal(adj, True)
        for a, b in RESIDUE_HEAVY_HEAVY_BOND_INDEXES[res_name]:
            adj[a, b] = True
            adj[b, a] = True
        for h_slot, y_slot in RESIDUE_HEAVY_HYDROGEN_BOND_INDEXES[res_name]:
            yi = NUM_HEAVY_SLOTS + y_slot
            adj[h_slot, yi] = True
            adj[yi, h_slot] = True
        # Distance <= 2 (self, 1-2, 1-3)
        dist2 = adj | (adj.astype(np.int32) @ adj.astype(np.int32) > 0)
        hh[r_idx] = dist2[:NUM_HEAVY_SLOTS, :NUM_HEAVY_SLOTS]
        hy[r_idx] = dist2[:NUM_HEAVY_SLOTS, NUM_HEAVY_SLOTS:]
        yy[r_idx] = dist2[NUM_HEAVY_SLOTS:, NUM_HEAVY_SLOTS:]

    return hh, hy, yy


INTRA_BONDED_HH, INTRA_BONDED_HY, INTRA_BONDED_YY = _build_intra_bonded_masks()


def _build_cross_peptide_masks() -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Exact 1-2 and 1-3 cross-peptide exclusion masks for prev residue i -> next residue i+1.

    Returns masks indexed by next residue type (for PRO CD / non-PRO H differences):
    - ``CROSS_PEPTIDE_HH[next_res_type]``: shape (15, 15), True where (prev_heavy, next_heavy) is 1-2 or 1-3
    - ``CROSS_PEPTIDE_HY[next_res_type]``: shape (15, 16), True where (prev_heavy, next_H) is 1-2 or 1-3
    """
    n_res = len(RESIDUE_TYPE_DECODER)
    hh = np.zeros((n_res, NUM_HEAVY_SLOTS, NUM_HEAVY_SLOTS), dtype=bool)
    hy = np.zeros((n_res, NUM_HEAVY_SLOTS, NUM_HYDROGEN_SLOTS), dtype=bool)

    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    c = BACKBONE_ATOM_TYPE_ENCODER["C"]
    o = BACKBONE_ATOM_TYPE_ENCODER["O"]
    n_slot = BACKBONE_ATOM_TYPE_ENCODER["N"]
    pro_cd = HEAVY_ATOM_TYPE_ENCODER["PRO"]["CD"]

    for next_idx, next_name in enumerate(RESIDUE_TYPE_DECODER):
        # 1-2: C[i] - N[i+1]
        hh[next_idx, c, n_slot] = True
        # 1-3: CA[i]-N[i+1], O[i]-N[i+1], C[i]-CA[i+1]
        hh[next_idx, ca, n_slot] = True
        hh[next_idx, o, n_slot] = True
        hh[next_idx, c, ca] = True
        if next_name == "PRO":
            # 1-3: C[i] - CD[PRO i+1]
            hh[next_idx, c, pro_cd] = True
        else:
            # 1-3: C[i] - H[i+1]
            h_slot = HYDROGEN_ATOM_TYPE_ENCODER[next_name]["H"]
            hy[next_idx, c, h_slot] = True

    return hh, hy


CROSS_PEPTIDE_HH, CROSS_PEPTIDE_HY = _build_cross_peptide_masks()

# Aromatic and proline rings in explicit cyclic polygon vertex order (NO sorted())
RESIDUE_RING_ATOM_NAMES: dict[str, list[list[str]]] = {
    "HIS": [["CG", "ND1", "CE1", "NE2", "CD2"]],
    "PHE": [["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]],
    "PRO": [["N", "CA", "CB", "CG", "CD"]],
    "TRP": [
        ["CG", "CD1", "NE1", "CE2", "CD2"],
        ["CE2", "CZ2", "CH2", "CZ3", "CE3", "CD2"],
    ],
    "TYR": [["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]],
}

RESIDUE_RING_GROUP: dict[str, list[NDArray[np.uint64]]] = {
    res_name: [
        np.array(
            [HEAVY_ATOM_TYPE_ENCODER[res_name][atom_name] for atom_name in ring_atoms],
            dtype=np.uint64,
        )
        for ring_atoms in rings
    ]
    for res_name, rings in RESIDUE_RING_ATOM_NAMES.items()
}

RING_RESIDUE_NAMES: frozenset[str] = frozenset(RESIDUE_RING_GROUP)

# Chiral centers and declarative tetrahedral specifications
CHIRAL_CENTERS: dict[str, tuple[str, ...]] = {
    res_name: (
        ()
        if res_name == "GLY"
        else ("CA", "CB")
        if res_name in {"ILE", "THR"}
        else ("CA",)
    )
    for res_name in RESIDUE_TYPE_DECODER
}

CHIRAL_CENTER_SPECS: dict[str, tuple[tuple[str, tuple[str, str, str, str], str], ...]] = {
    res_name: (
        ()
        if res_name == "GLY"
        else (
            ("CA", ("CB", "N", "C", "CA"), "<"),
            ("CB", ("CG2", "CA", "CG1", "CB"), "<"),
        )
        if res_name == "ILE"
        else (
            ("CA", ("CB", "N", "C", "CA"), "<"),
            ("CB", ("CG2", "OG1", "CA", "CB"), ">="),
        )
        if res_name == "THR"
        else (("CA", ("CB", "N", "C", "CA"), "<"),)
    )
    for res_name in RESIDUE_TYPE_DECODER
}

# Backbone hydrogen slot counts (kept for legacy callers/tests)
BACKBONE_HYDROGEN_COUNT: dict[str, int] = {
    res_name: 6 if res_name == "GLY" else 3 if res_name == "PRO" else 5
    for res_name in RESIDUE_TYPE_DECODER
}

# Element-accurate X-H bond lengths in Angstroms
ELEMENT_XH_BOND_LENGTHS: dict[str, float] = {
    "C": 1.09,
    "N": 1.01,
    "O": 0.96,
    "S": 1.34,
}

# Intra-residue heavy-heavy covalent bond length bounds in Angstroms
BOND_LENGTH_MIN: Final[float] = 0.85
BOND_LENGTH_MAX: Final[float] = 1.90
BOND_LENGTH_SULFUR_MAX: Final[float] = 2.15

# Standard Bondi van der Waals radii (Angstroms) for steric obstacle calculations
ELEMENT_VDW_RADII: dict[str, float] = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "SE": 1.90,
    "NA": 2.27,
    "MG": 1.73,
    "K": 2.75,
    "CA": 2.31,
    "FE": 1.94,
    "ZN": 1.39,
    "CU": 1.40,
    "MN": 1.97,
}

# Per-atom-slot element symbols
HEAVY_ATOM_ELEMENTS: list[list[str]] = [
    [atom_name[0] for atom_name in atom_names]
    for atom_names in HEAVY_ATOM_TYPE_DECODER
]

HYDROGEN_ATOM_ELEMENTS: list[list[str]] = [
    ["H" for _ in atom_names]
    for atom_names in HYDROGEN_ATOM_TYPE_DECODER
]


def _snap_angle_cos(deg: float) -> tuple[float, float]:
    """Return (cos(deg), sin(deg)), snapping 60/90/120 degrees cleanly to exact values."""
    if abs(deg - 90.0) < 1e-6:
        return 0.0, 1.0
    if abs(deg - 60.0) < 1e-6:
        return 0.5, math.sqrt(0.75)
    if abs(deg - 120.0) < 1e-6:
        return -0.5, math.sqrt(0.75)
    rad = math.radians(deg)
    return math.cos(rad), math.sin(rad)


def cell_params_to_box_vectors(
    a: float,
    b: float,
    c: float,
    alpha_deg: float = 90.0,
    beta_deg: float = 90.0,
    gamma_deg: float = 90.0,
) -> NDArray[np.float64] | None:
    """Convert crystallographic cell parameters (Å, degrees) to (3, 3) Cartesian box vectors (Å)."""
    if not all(np.isfinite([a, b, c, alpha_deg, beta_deg, gamma_deg])):
        return None
    if a <= 0.0 or b <= 0.0 or c <= 0.0:
        return None
    if not (0.0 < alpha_deg < 180.0 and 0.0 < beta_deg < 180.0 and 0.0 < gamma_deg < 180.0):
        return None

    cos_a, _ = _snap_angle_cos(alpha_deg)
    cos_b, _ = _snap_angle_cos(beta_deg)
    cos_g, sin_g = _snap_angle_cos(gamma_deg)
    if abs(sin_g) < 1e-12:
        return None

    ax, ay, az = a, 0.0, 0.0
    bx, by, bz = b * cos_g, b * sin_g, 0.0
    cx = c * cos_b
    cy = c * (cos_a - cos_b * cos_g) / sin_g
    cz_sq = c * c - cx * cx - cy * cy
    if cz_sq <= 0.0:
        return None
    cz = math.sqrt(cz_sq)
    return np.array([[ax, ay, az], [bx, by, bz], [cx, cy, cz]], dtype=np.float64)


def box_vectors_to_cell_params(
    vectors: NDArray[np.floating],
) -> tuple[float, float, float, float, float, float] | None:
    """Convert (3, 3) Cartesian box vectors (Å) to (a, b, c, alpha, beta, gamma) in (Å, deg)."""
    v = np.asarray(vectors, dtype=np.float64)
    if v.shape != (3, 3) or not np.isfinite(v).all():
        return None
    a = float(np.linalg.norm(v[0]))
    b = float(np.linalg.norm(v[1]))
    c = float(np.linalg.norm(v[2]))
    if a <= 0.0 or b <= 0.0 or c <= 0.0:
        return None
    det = float(np.linalg.det(v))
    if abs(det) <= 1e-6 * a * b * c:
        return None
    alpha = math.degrees(math.acos(float(np.clip(np.dot(v[1], v[2]) / (b * c), -1.0, 1.0))))
    beta = math.degrees(math.acos(float(np.clip(np.dot(v[0], v[2]) / (a * c), -1.0, 1.0))))
    gamma = math.degrees(math.acos(float(np.clip(np.dot(v[0], v[1]) / (a * b), -1.0, 1.0))))
    if not (0.0 < alpha < 180.0 and 0.0 < beta < 180.0 and 0.0 < gamma < 180.0):
        return None
    return a, b, c, alpha, beta, gamma


def parse_cryst1_params(cryst1: str) -> tuple[float, float, float, float, float, float, str, int] | None:
    """Parse a PDB CRYST1 record into (a, b, c, alpha, beta, gamma, space_group, z_val)."""
    if not cryst1 or not cryst1.startswith("CRYST1"):
        return None
    padded = cryst1.rstrip("\r\n").ljust(70)
    try:
        a = float(padded[6:15])
        b = float(padded[15:24])
        c = float(padded[24:33])
        alpha = float(padded[33:40])
        beta = float(padded[40:47])
        gamma = float(padded[47:54])
    except ValueError:
        return None
    sg = padded[55:66].strip() or "P 1"
    z_str = padded[66:70].strip()
    try:
        z_val = int(z_str) if z_str else 1
    except ValueError:
        z_val = 1
    return a, b, c, alpha, beta, gamma, sg, z_val


def parse_cryst1_box(cryst1: str | None) -> NDArray[np.float64] | None:
    """Parse a PDB CRYST1 line into (3, 3) Cartesian box vectors in Angstroms."""
    if not cryst1:
        return None
    params = parse_cryst1_params(cryst1)
    if params is None:
        return None
    a, b, c, alpha, beta, gamma, _, _ = params
    return cell_params_to_box_vectors(a, b, c, alpha, beta, gamma)


def _format_cryst1_length(val: float) -> str:
    for fmt in ("9.3f", "9.2f", "9.1f", "9.0f"):
        s = format(val, fmt)
        if len(s) == 9:
            return s
    if val >= 1e9:
        return "999999999"
    if val <= -1e8:
        return "-99999999"
    return format(val, "9.0f")[:9]


def _format_cryst1_angle(val: float) -> str:
    for fmt in ("7.2f", "7.1f", "7.0f"):
        s = format(val, fmt)
        if len(s) == 7:
            return s
    if val >= 1e7:
        return "9999999"
    if val <= -1e6:
        return "-999999"
    return format(val, "7.0f")[:7]


def format_cryst1_from_cell(
    a: float,
    b: float,
    c: float,
    alpha: float = 90.0,
    beta: float = 90.0,
    gamma: float = 90.0,
    space_group: str = "P 1",
    z_value: int = 1,
) -> str:
    """Format a standard 70-character PDB CRYST1 record from cell parameters."""
    sg = (space_group.strip() or "P 1")[:11]
    z_clamped = max(-999, min(9999, int(z_value)))
    return (
        f"CRYST1"
        f"{_format_cryst1_length(a)}{_format_cryst1_length(b)}{_format_cryst1_length(c)}"
        f"{_format_cryst1_angle(alpha)}{_format_cryst1_angle(beta)}{_format_cryst1_angle(gamma)}"
        f" {sg:<11}{z_clamped:4d}"
    )


_NON_HYDROGEN_H_ELEMENTS: Final[frozenset[str]] = frozenset({"HG", "HE", "HF", "HO", "HS"})
_UNAMBIGUOUS_TWO_LETTER_ELEMENTS: Final[frozenset[str]] = frozenset(
    {"FE", "ZN", "CL", "BR", "MG", "MN", "CU", "SE"}
)


def is_hydrogen_hetatm_name(atom_name: str, element: str = "") -> bool:
    """Return True if a HETATM/passthrough atom represents hydrogen or deuterium."""
    elem = element.strip().upper()
    if elem and elem not in (".", "?"):
        return elem in ("H", "D")
    stripped = atom_name.strip().lstrip("0123456789").upper()
    if not stripped:
        return False
    if stripped.startswith("H"):
        return stripped not in _NON_HYDROGEN_H_ELEMENTS
    return stripped == "D" or (len(stripped) >= 2 and stripped[0] == "D" and stripped[1].isdigit())


def infer_hetatm_element(atom_name: str, element: str = "", res_name: str = "") -> str:
    """Infer a canonical uppercase element symbol for a HETATM/passthrough record."""
    elem = element.strip().upper()
    if elem and elem not in (".", "?"):
        return elem
    raw = atom_name.strip().upper()
    if not raw:
        return "C"
    if is_hydrogen_hetatm_name(atom_name, ""):
        core_h = raw.lstrip("0123456789")
        return "D" if core_h.startswith("D") else "H"

    core = raw.lstrip("0123456789")
    if not core:
        return "C"

    res = res_name.strip().upper()
    if len(core) >= 2 and (len(core) == 2 or not core[2].isalpha()):
        prefix2 = core[:2]
        if prefix2 in _UNAMBIGUOUS_TWO_LETTER_ELEMENTS:
            return prefix2
        if prefix2 == "HG" and (core == "HG" or res == "HG"):
            return "HG"
        if prefix2 == "CA":
            return "CA" if (not res or res in {"CA", "CA2", "CAL"}) else "C"
        if prefix2 == "NA":
            return "NA" if (not res or res in {"NA", "NA1", "SOD"}) else "N"

    for ch in core:
        if ch.isalpha():
            return ch
    return "C"


@dataclass(frozen=True)
class TerminalCaps:
    """Detected covalent N-terminal ACE and C-terminal NME caps mapped by protein residue index."""

    ace_by_res: dict[int, list[int]]
    nme_by_res: dict[int, list[int]]
    ace_c_idx: dict[int, int]
    nme_n_idx: dict[int, int]


def detect_terminal_caps(system: System) -> TerminalCaps:
    """Detect N-terminal ACE and C-terminal NME caps attached to chain termini."""
    ace_by_res: dict[int, list[int]] = {}
    nme_by_res: dict[int, list[int]] = {}
    ace_c_idx: dict[int, int] = {}
    nme_n_idx: dict[int, int] = {}

    n_res = len(system)
    if n_res == 0 or not system.hetatm_records:
        return TerminalCaps(
            ace_by_res=ace_by_res,
            nme_by_res=nme_by_res,
            ace_c_idx=ace_c_idx,
            nme_n_idx=nme_n_idx,
        )

    hetatms = system.hetatm_records
    groups: list[tuple[str, list[int]]] = []
    cur_key: tuple[str, int, str, str] | None = None
    cur_indices: list[int] = []
    for idx, rec in enumerate(hetatms):
        rname = rec.res_name.strip().upper()
        if rname in ("ACE", "NME"):
            key = (rec.chain_name, int(rec.res_num), rec.ins_code, rname)
            if cur_key == key:
                cur_indices.append(idx)
            else:
                if cur_key is not None:
                    groups.append((cur_key[3], cur_indices))
                cur_key = key
                cur_indices = [idx]
        else:
            if cur_key is not None:
                groups.append((cur_key[3], cur_indices))
                cur_key = None
                cur_indices = []
    if cur_key is not None:
        groups.append((cur_key[3], cur_indices))

    if not groups:
        return TerminalCaps(
            ace_by_res=ace_by_res,
            nme_by_res=nme_by_res,
            ace_c_idx=ace_c_idx,
            nme_n_idx=nme_n_idx,
        )

    nter_flag = LOC_TYPE_ENCODER["NTER"]
    cter_flag = LOC_TYPE_ENCODER["CTER"]
    n_slot = BACKBONE_ATOM_TYPE_ENCODER["N"]
    ca_slot = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    c_slot = BACKBONE_ATOM_TYPE_ENCODER["C"]
    chain_names = system.chain_names

    cap_specs = {
        "ACE": ("C", 0, nter_flag, n_slot, ace_by_res, ace_c_idx),
        "NME": ("N", -1, cter_flag, c_slot, nme_by_res, nme_n_idx),
    }

    for cap_type, group_idxs in groups:
        anchor_name, res_offset, loc_flag, prot_slot, target_by_res, target_anchor_idx = cap_specs[cap_type]
        anchor_idx: int | None = None
        for k in group_idxs:
            if hetatms[k].atom_name.strip().upper() == anchor_name:
                anchor_idx = k
                break

        matched_r: int | None = None
        group_chain = hetatms[group_idxs[0]].chain_name.strip()
        before_vals = {
            b_idx for k in group_idxs if (b_idx := hetatms[k].before_residue_idx) is not None
        }
        any_ter = any(
            hetatms[k].ter_after if cap_type == "ACE" else hetatms[k].ter_before
            for k in group_idxs
        )
        if not any_ter and len(before_vals) == 1:
            cand_r = next(iter(before_vals)) + res_offset
            if (
                0 <= cand_r < n_res
                and (int(system.loc_types[cand_r]) & loc_flag) != 0
                and (chain_names is None or group_chain == str(chain_names[cand_r]).strip())
            ):
                matched_r = cand_r

        if matched_r is None and anchor_idx is not None:
            anc_rec = hetatms[anchor_idx]
            if math.isfinite(anc_rec.x) and math.isfinite(anc_rec.y) and math.isfinite(anc_rec.z):
                anc_pos = np.array([anc_rec.x, anc_rec.y, anc_rec.z], dtype=np.float64)
                best_dist = float("inf")
                for r_idx in range(n_res):
                    if (int(system.loc_types[r_idx]) & loc_flag) == 0:
                        continue
                    if chain_names is not None and group_chain != str(chain_names[r_idx]).strip():
                        continue
                    prot_atom = system.heavy_coordinates[r_idx, prot_slot]
                    if np.isfinite(prot_atom).all():
                        dist = float(np.linalg.norm(anc_pos - prot_atom.astype(np.float64)))
                        if dist <= 1.8 and dist < best_dist:
                            best_dist = dist
                            matched_r = r_idx
                    else:
                        prot_ca = system.heavy_coordinates[r_idx, ca_slot]
                        if np.isfinite(prot_ca).all():
                            dist = float(np.linalg.norm(anc_pos - prot_ca.astype(np.float64)))
                            if dist <= 3.0 and dist < best_dist:
                                best_dist = dist
                                matched_r = r_idx

        if matched_r is not None:
            target_by_res.setdefault(matched_r, []).extend(group_idxs)
            if anchor_idx is not None and matched_r not in target_anchor_idx:
                target_anchor_idx[matched_r] = anchor_idx

    return TerminalCaps(
        ace_by_res=ace_by_res,
        nme_by_res=nme_by_res,
        ace_c_idx=ace_c_idx,
        nme_n_idx=nme_n_idx,
    )


def peptide_linked_mask(system: System) -> NDArray[np.bool_]:
    """Return boolean mask of length max(0, N - 1) where residue i is peptide-linked to i+1."""
    if len(system) < 2:
        return np.empty(0, dtype=bool)
    cter_flag = LOC_TYPE_ENCODER["CTER"]
    nter_flag = LOC_TYPE_ENCODER["NTER"]
    return np.asarray(
        (system.chain_ids[:-1] == system.chain_ids[1:])
        & ((system.loc_types[:-1] & cter_flag) == 0)
        & ((system.loc_types[1:] & nter_flag) == 0),
        dtype=bool,
    )


def iter_cap_exclusions(
    system: System,
    terminal_caps: TerminalCaps | None = None,
) -> Iterator[tuple[int, int, tuple[int, ...], tuple[int, ...]]]:
    """Yield (res_idx, het_rec_idx, heavy_slots, hydro_slots) for bonded ACE/NME cap atoms."""
    hetatms = system.hetatm_records
    if not hetatms:
        return
    caps = terminal_caps if terminal_caps is not None else detect_terminal_caps(system)

    n_slot = BACKBONE_ATOM_TYPE_ENCODER["N"]
    ca_slot = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    c_slot = BACKBONE_ATOM_TYPE_ENCODER["C"]
    o_slot = BACKBONE_ATOM_TYPE_ENCODER["O"]
    pro_cd_slot = HEAVY_ATOM_TYPE_ENCODER["PRO"]["CD"]
    amide_h_slot = 3

    for r_idx in caps.ace_c_idx:
        is_pro = RESIDUE_TYPE_DECODER[int(system.residue_types[r_idx])] == "PRO"
        for het_idx in caps.ace_by_res.get(r_idx, ()):
            aname = hetatms[het_idx].atom_name.strip().upper()
            if aname == "C":
                if is_pro:
                    yield r_idx, het_idx, (n_slot, ca_slot, pro_cd_slot), ()
                else:
                    yield r_idx, het_idx, (n_slot, ca_slot), (amide_h_slot,)
            elif aname in ("CH3", "O"):
                yield r_idx, het_idx, (n_slot,), ()

    for r_idx in caps.nme_n_idx:
        for het_idx in caps.nme_by_res.get(r_idx, ()):
            aname = hetatms[het_idx].atom_name.strip().upper()
            if aname == "N":
                yield r_idx, het_idx, (c_slot, ca_slot, o_slot), ()
            elif aname in ("C", "CH3", "H", "HN"):
                yield r_idx, het_idx, (c_slot,), ()


def find_isolated_single_residues(
    system: System,
    cutoff: float,
    ca_tree: cKDTree | None,
    mask: NDArray[np.bool_] | None = None,
    *,
    include_nonfinite_ca: bool = False,
) -> list[int]:
    """Return sorted indices of single-residue (NTER|CTER) fragments with no CA neighbors within cutoff."""
    if len(system) == 0:
        return []
    cond = (system.loc_types & 0b11) == 0b11
    if mask is not None:
        cond = cond & mask
    single_idxs = np.flatnonzero(cond)
    if len(single_idxs) == 0:
        return []

    ca_slot = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    ca_all = system.heavy_coordinates[:, ca_slot, :]
    finite_ca: NDArray[np.bool_] = np.asarray(np.isfinite(ca_all).all(axis=1), dtype=bool)
    single_finite = finite_ca[single_idxs]

    isolated: list[int] = []
    if include_nonfinite_ca:
        isolated.extend(int(i) for i in single_idxs[~single_finite])

    valid_singles = single_idxs[single_finite]
    if len(valid_singles) > 0:
        if ca_tree is not None:
            nbr_lists = ca_tree.query_ball_point(ca_all[valid_singles], r=cutoff)
            for r_i, nbrs in zip(valid_singles.tolist(), nbr_lists, strict=True):
                if all(int(nb) == r_i for nb in nbrs):
                    isolated.append(r_i)
        else:
            cutoff_sq = cutoff * cutoff
            for r_i in valid_singles.tolist():
                diff = ca_all - ca_all[r_i]
                d2 = np.sum(diff * diff, axis=-1)
                valid_d2 = finite_ca.copy()
                valid_d2[r_i] = False
                if not np.any(d2[valid_d2] <= cutoff_sq):
                    isolated.append(r_i)
    isolated.sort()
    return isolated


def detect_disulfide_bonds_from_arrays(
    residue_types: NDArray[np.uint8],
    heavy_coordinates: NDArray[np.float32],
    max_distance: float = 2.5,
    min_distance: float = 1.5,
    *,
    protonation_states: NDArray[np.object_] | None = None,
    exclude_mask: NDArray[np.bool_] | None = None,
) -> list[tuple[int, int]]:
    """Detect unique disulfide bonds (CYS SG-SG pairs within [min_distance, max_distance] Å)."""
    if max_distance < 0.0 or min_distance > max_distance:
        return []

    cys_type = RESIDUE_TYPE_ENCODER["CYS"]
    sg_slot = HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]
    cys_indices = np.flatnonzero(residue_types == cys_type)
    if len(cys_indices) < 2:
        return []

    if exclude_mask is not None:
        cys_indices = cys_indices[~exclude_mask[cys_indices]]
    if protonation_states is not None and len(cys_indices) > 0:
        keep = np.array(
            [str(protonation_states[idx] or "").strip().upper() != "CYM" for idx in cys_indices],
            dtype=bool,
        )
        cys_indices = cys_indices[keep]
    if len(cys_indices) < 2:
        return []

    sg_coords = heavy_coordinates[cys_indices, sg_slot, :]
    valid_mask = np.isfinite(sg_coords).all(axis=1)
    valid_cys_indices = cys_indices[valid_mask]
    if len(valid_cys_indices) < 2:
        return []

    valid_sg_coords = sg_coords[valid_mask]
    if len(valid_sg_coords) <= 64:
        diff = valid_sg_coords[:, None, :] - valid_sg_coords[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        upper_i, upper_j = np.triu_indices(len(valid_sg_coords), k=1)
        within = d2[upper_i, upper_j] <= (max_distance * max_distance + 1e-6)
        if not np.any(within):
            return []
        raw_pairs = np.column_stack((upper_i[within], upper_j[within]))
    else:
        from scipy.spatial import cKDTree

        tree = cKDTree(valid_sg_coords)
        raw_pairs = tree.query_pairs(r=max_distance, output_type="ndarray")
        if len(raw_pairs) == 0:
            return []

    diffs = valid_sg_coords[raw_pairs[:, 0]] - valid_sg_coords[raw_pairs[:, 1]]
    dists = np.linalg.norm(diffs, axis=-1)

    candidates: list[tuple[float, int, int]] = []
    for (a, b), dist in zip(raw_pairs, dists, strict=True):
        dist_f = float(dist)
        if min_distance <= dist_f <= max_distance:
            res_i = int(valid_cys_indices[a])
            res_j = int(valid_cys_indices[b])
            if res_i > res_j:
                res_i, res_j = res_j, res_i
            candidates.append((dist_f, res_i, res_j))

    if not candidates:
        return []

    candidates.sort()
    used: set[int] = set()
    bonds: list[tuple[int, int]] = []
    for _, res_i, res_j in candidates:
        if res_i in used or res_j in used:
            continue
        used.add(res_i)
        used.add(res_j)
        bonds.append((res_i, res_j))

    bonds.sort()
    return bonds


def detect_disulfide_bonds(
    system: System,
    max_distance: float = 2.5,
    min_distance: float = 1.5,
    *,
    exclude_single_residue: bool = False,
) -> list[tuple[int, int]]:
    """Detect unique disulfide bonds (CYS SG-SG pairs within [min_distance, max_distance] Å)."""
    exclude_mask: NDArray[np.bool_] | None = None
    if exclude_single_residue:
        exclude_mask = (system.loc_types & 0b11) == 0b11
    return detect_disulfide_bonds_from_arrays(
        system.residue_types,
        system.heavy_coordinates,
        max_distance=max_distance,
        min_distance=min_distance,
        protonation_states=system.protonation_states,
        exclude_mask=exclude_mask,
    )


def detect_disulfide_residues(
    system: System,
    max_distance: float = 2.5,
    min_distance: float = 1.5,
    *,
    exclude_single_residue: bool = False,
) -> set[int]:
    """Return the set of residue indices participating in disulfide bonds."""
    return {
        idx
        for pair in detect_disulfide_bonds(
            system,
            max_distance=max_distance,
            min_distance=min_distance,
            exclude_single_residue=exclude_single_residue,
        )
        for idx in pair
    }
