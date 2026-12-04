from collections import OrderedDict
from enum import Enum
from typing import Final

import numpy as np
from numpy.typing import NDArray

from cgback.system import System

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
    ("ASP", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6)])),
    ("CYS", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6), ("HG", 7)])),
    ("GLN", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6), ("HG2", 7), ("HG3", 8), ("HE21", 9), ("HE22", 10)])),
    ("GLU", OrderedDict([("H1", 0), ("H2", 1), ("H3", 2), ("H", 3), ("HA", 4), ("HB2", 5), ("HB3", 6), ("HG2", 7), ("HG3", 8)])),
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

# Define location bitmask constants to avoid enum overhead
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
ATOM_DECODER: dict[int, str] = {idx: name for idx, name in enumerate(ATOM_NAME_LIST)}

RESIDUE_NAME_LIST: list[str] = sorted(ATOM_NAME_DICT.keys())
RESIDUE_ENCODER: dict[str, int] = {name: idx for idx, name in enumerate(RESIDUE_NAME_LIST)}
RESIDUE_DECODER: dict[int, str] = {idx: name for idx, name in enumerate(RESIDUE_NAME_LIST)}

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

# Alternative residue and atom names (CHARMM/AMBER/RCSB variants)
ALTERNATIVE_RESIDUE_NAME: OrderedDict[str, str] = OrderedDict([
    ("HSD", "HIS"),
    ("HSE", "HIS"),
    ("HSP", "HIS"),
    ("HID", "HIS"),
    ("HIE", "HIS"),
    ("HIP", "HIS"),
    ("CYX", "CYS"),
    ("ASH", "ASP"),
    ("GLH", "GLU"),
    ("LYN", "LYS"),
    ("MSE", "MET"),
])

ALTERNATIVE_HEAVY_ATOM_NAME: OrderedDict[str, OrderedDict[str, str]] = OrderedDict(
    (
        res_name,
        OrderedDict(
            [("OT1", "O"), ("OT2", "OXT")]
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
    ("CYS", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3")])),
    ("GLN", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3"), ("HG1", "HG3")])),
    ("GLU", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3"), ("HG1", "HG3")])),
    ("GLY", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HA1", "HA3")])),
    ("HIS", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3")])),
    ("ILE", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HG11", "HG13"), ("HD1", "HD11"), ("HD2", "HD12"), ("HD3", "HD13")])),
    ("LEU", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3")])),
    ("LYS", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3"), ("HG1", "HG3"), ("HD1", "HD3"), ("HE1", "HE3")])),
    ("MET", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3"), ("HG1", "HG3")])),
    ("PHE", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3")])),
    ("PRO", OrderedDict([("HT1", "H1"), ("HT2", "H2"), ("HB1", "HB3"), ("HG1", "HG3"), ("HD1", "HD3")])),
    ("SER", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3"), ("HG1", "HG")])),
    ("THR", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3")])),
    ("TRP", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3")])),
    ("TYR", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3"), ("HB1", "HB3")])),
    ("VAL", OrderedDict([("HN", "H"), ("HT1", "H1"), ("HT2", "H2"), ("HT3", "H3")])),
])

# Covalent bond tables (heavy-heavy and heavy-hydrogen)
RESIDUE_HEAVY_HEAVY_BOND_NAMES: dict[str, list[list[str]]] = {
    "ALA": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["OXT", "C"],
    ],
    "ARG": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "CG"], ["CG", "CD"], ["CD", "NE"], ["NE", "CZ"], ["CZ", "NH1"], ["CZ", "NH2"], ["OXT", "C"],
    ],
    "ASN": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "CG"], ["CG", "OD1"], ["CG", "ND2"], ["OXT", "C"],
    ],
    "ASP": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "CG"], ["CG", "OD1"], ["CG", "OD2"], ["OXT", "C"],
    ],
    "CYS": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "SG"], ["OXT", "C"],
    ],
    "GLN": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "CG"], ["CG", "CD"], ["CD", "OE1"], ["CD", "NE2"], ["OXT", "C"],
    ],
    "GLU": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "CG"], ["CG", "CD"], ["CD", "OE1"], ["CD", "OE2"], ["OXT", "C"],
    ],
    "GLY": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["OXT", "C"],
    ],
    "HIS": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "CG"], ["CG", "ND1"], ["ND1", "CE1"], ["CE1", "NE2"], ["NE2", "CD2"], ["CD2", "CG"], ["OXT", "C"],
    ],
    "ILE": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "CG1"], ["CB", "CG2"], ["CG1", "CD1"], ["OXT", "C"],
    ],
    "LEU": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "CG"], ["CG", "CD1"], ["CG", "CD2"], ["OXT", "C"],
    ],
    "LYS": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "CG"], ["CG", "CD"], ["CD", "CE"], ["CE", "NZ"], ["OXT", "C"],
    ],
    "MET": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "CG"], ["CG", "SD"], ["SD", "CE"], ["OXT", "C"],
    ],
    "PHE": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "CG"], ["CG", "CD1"], ["CD1", "CE1"], ["CE1", "CZ"], ["CZ", "CE2"], ["CE2", "CD2"], ["CD2", "CG"], ["OXT", "C"],
    ],
    "PRO": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "CG"], ["CG", "CD"], ["CD", "N"], ["OXT", "C"],
    ],
    "SER": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "OG"], ["OXT", "C"],
    ],
    "THR": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "OG1"], ["CB", "CG2"], ["OXT", "C"],
    ],
    "TRP": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "CG"], ["CG", "CD2"], ["CD2", "CE3"], ["CE3", "CZ3"], ["CZ3", "CH2"], ["CH2", "CZ2"], ["CZ2", "CE2"], ["CE2", "CD2"], ["CE2", "NE1"], ["NE1", "CD1"], ["CD1", "CG"], ["OXT", "C"],
    ],
    "TYR": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "CG"], ["CG", "CD1"], ["CD1", "CE1"], ["CE1", "CZ"], ["CZ", "OH"], ["CZ", "CE2"], ["CE2", "CD2"], ["CD2", "CG"], ["OXT", "C"],
    ],
    "VAL": [
        ["N", "CA"], ["CA", "C"], ["C", "O"], ["CA", "CB"], ["CB", "CG1"], ["CB", "CG2"], ["OXT", "C"],
    ],
}

RESIDUE_HEAVY_HEAVY_BOND_INDEXES: dict[str, list[list[int]]] = {
    res_name: [
        [HEAVY_ATOM_TYPE_ENCODER[res_name][atom1], HEAVY_ATOM_TYPE_ENCODER[res_name][atom2]]
        for atom1, atom2 in bonds
    ]
    for res_name, bonds in RESIDUE_HEAVY_HEAVY_BOND_NAMES.items()
}

RESIDUE_HEAVY_HYDROGEN_BOND_NAMES: dict[str, list[list[str]]] = {
    "ALA": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB1"], ["CB", "HB2"], ["CB", "HB3"],
    ],
    "ARG": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB2"], ["CB", "HB3"],
        ["CG", "HG2"], ["CG", "HG3"],
        ["CD", "HD2"], ["CD", "HD3"],
        ["NE", "HE"],
        ["NH1", "HH11"], ["NH1", "HH12"],
        ["NH2", "HH21"], ["NH2", "HH22"],
    ],
    "ASN": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB2"], ["CB", "HB3"],
        ["ND2", "HD21"], ["ND2", "HD22"],
    ],
    "ASP": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB2"], ["CB", "HB3"],
    ],
    "CYS": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB2"], ["CB", "HB3"],
        ["SG", "HG"],
    ],
    "GLN": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB2"], ["CB", "HB3"],
        ["CG", "HG2"], ["CG", "HG3"],
        ["NE2", "HE21"], ["NE2", "HE22"],
    ],
    "GLU": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB2"], ["CB", "HB3"],
        ["CG", "HG2"], ["CG", "HG3"],
    ],
    "GLY": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA2"], ["CA", "HA3"],
    ],
    "HIS": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB2"], ["CB", "HB3"],
        ["ND1", "HD1"],
        ["CE1", "HE1"],
        ["CD2", "HD2"],
        ["NE2", "HE2"],
    ],
    "ILE": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB"],
        ["CG1", "HG12"], ["CG1", "HG13"],
        ["CD1", "HD11"], ["CD1", "HD12"], ["CD1", "HD13"],
        ["CG2", "HG21"], ["CG2", "HG22"], ["CG2", "HG23"],
    ],
    "LEU": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB2"], ["CB", "HB3"],
        ["CG", "HG"],
        ["CD1", "HD11"], ["CD1", "HD12"], ["CD1", "HD13"],
        ["CD2", "HD21"], ["CD2", "HD22"], ["CD2", "HD23"],
    ],
    "LYS": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB2"], ["CB", "HB3"],
        ["CG", "HG2"], ["CG", "HG3"],
        ["CD", "HD2"], ["CD", "HD3"],
        ["CE", "HE2"], ["CE", "HE3"],
        ["NZ", "HZ1"], ["NZ", "HZ2"], ["NZ", "HZ3"],
    ],
    "MET": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB2"], ["CB", "HB3"],
        ["CG", "HG2"], ["CG", "HG3"],
        ["CE", "HE1"], ["CE", "HE2"], ["CE", "HE3"],
    ],
    "PHE": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB2"], ["CB", "HB3"],
        ["CD1", "HD1"],
        ["CE1", "HE1"],
        ["CD2", "HD2"],
        ["CE2", "HE2"],
        ["CZ", "HZ"],
    ],
    "PRO": [
        ["N", "H1"], ["N", "H2"],
        ["CA", "HA"],
        ["CB", "HB2"], ["CB", "HB3"],
        ["CG", "HG2"], ["CG", "HG3"],
        ["CD", "HD2"], ["CD", "HD3"],
    ],
    "SER": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB2"], ["CB", "HB3"],
        ["OG", "HG"],
    ],
    "THR": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB"],
        ["OG1", "HG1"],
        ["CG2", "HG21"], ["CG2", "HG22"], ["CG2", "HG23"],
    ],
    "TRP": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB2"], ["CB", "HB3"],
        ["CD1", "HD1"],
        ["NE1", "HE1"],
        ["CZ2", "HZ2"],
        ["CH2", "HH2"],
        ["CZ3", "HZ3"],
        ["CE3", "HE3"],
    ],
    "TYR": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB2"], ["CB", "HB3"],
        ["CD1", "HD1"],
        ["CE1", "HE1"],
        ["CD2", "HD2"],
        ["CE2", "HE2"],
        ["OH", "HH"],
    ],
    "VAL": [
        ["N", "H"], ["N", "H1"], ["N", "H2"], ["N", "H3"],
        ["CA", "HA"],
        ["CB", "HB"],
        ["CG1", "HG11"], ["CG1", "HG12"], ["CG1", "HG13"],
        ["CG2", "HG21"], ["CG2", "HG22"], ["CG2", "HG23"],
    ],
}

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

# Backbone hydrogen slot counts (for adjacent-residue clash masking)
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

# Per-atom-slot element symbols
HEAVY_ATOM_ELEMENTS: list[list[str]] = [
    [atom_name[0] for atom_name in atom_names]
    for atom_names in HEAVY_ATOM_TYPE_DECODER
]

HYDROGEN_ATOM_ELEMENTS: list[list[str]] = [
    ["H" for _ in atom_names]
    for atom_names in HYDROGEN_ATOM_TYPE_DECODER
]

HEAVY_ATOM_ELEMENT_DICT: dict[str, dict[str, str]] = {
    res_name: {atom_name: atom_name[0] for atom_name in atom_names}
    for res_name, atom_names in HEAVY_ATOM_TYPE_ENCODER.items()
}

HYDROGEN_ATOM_ELEMENT_DICT: dict[str, dict[str, str]] = {
    res_name: {atom_name: "H" for atom_name in atom_names}
    for res_name, atom_names in HYDROGEN_ATOM_TYPE_ENCODER.items()
}


def detect_disulfide_bonds(
    system: System,
    max_distance: float = 2.5,
    min_distance: float = 1.5,
) -> list[tuple[int, int]]:
    """Detect unique disulfide bonds (CYS SG-SG pairs within [min_distance, max_distance] Å)."""
    if max_distance < 0.0 or min_distance > max_distance:
        return []

    cys_type = RESIDUE_TYPE_ENCODER["CYS"]
    sg_slot = HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]
    cys_indices = np.flatnonzero(system.residue_types == cys_type)
    if len(cys_indices) < 2:
        return []

    sg_coords = system.heavy_coordinates[cys_indices, sg_slot, :]
    valid_mask = np.isfinite(sg_coords).all(axis=1)
    valid_cys_indices = cys_indices[valid_mask]
    if len(valid_cys_indices) < 2:
        return []

    valid_sg_coords = sg_coords[valid_mask]
    from scipy.spatial import KDTree

    tree = KDTree(valid_sg_coords)
    raw_pairs = tree.query_pairs(r=max_distance)
    if not raw_pairs:
        return []

    candidates: list[tuple[float, int, int]] = []
    for a, b in raw_pairs:
        dist = float(np.linalg.norm(valid_sg_coords[a] - valid_sg_coords[b]))
        if min_distance <= dist <= max_distance:
            res_i = int(valid_cys_indices[a])
            res_j = int(valid_cys_indices[b])
            if res_i > res_j:
                res_i, res_j = res_j, res_i
            candidates.append((dist, res_i, res_j))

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


def detect_disulfide_residues(
    system: System,
    max_distance: float = 2.5,
    min_distance: float = 1.5,
) -> set[int]:
    """Return the set of residue indices participating in disulfide bonds."""
    return {
        idx
        for pair in detect_disulfide_bonds(
            system,
            max_distance=max_distance,
            min_distance=min_distance,
        )
        for idx in pair
    }
