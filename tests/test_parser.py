import gzip
import inspect
import logging
from pathlib import Path

import numpy as np
import pytest

import cgback.parser as parser_mod
from cgback.hydrogen import update_hydrogen_coordinates
from cgback.parser import (
    HEAVY_ATOM_TYPE_ENCODER,
    HYDROGEN_ATOM_TYPE_ENCODER,
    LOC_TYPE_ENCODER,
    RESIDUE_TYPE_ENCODER,
    _format_pdb_atom_name,
    _format_pdb_resnum,
    _format_pdb_serial,
    _parse_pdb_int,
    make_intermediate_path,
    system_from_cif_path,
    system_from_pdb_path,
    systems_from_cif_path,
    systems_from_pdb_path,
    write_cif_from_system,
    write_cif_models,
    write_pdb_from_system,
    write_pdb_models,
)
from cgback.system import HetatmRecord, System


def test_wwpdb_col14_atom_name_alignment():
    # 1-3 char standard elements align at col 14 (" N  ", " CA ", " CB ", " HA2")
    assert _format_pdb_atom_name("N", "N") == " N  "
    assert _format_pdb_atom_name("CA", "C") == " CA "
    assert _format_pdb_atom_name("HA2", "H") == " HA2"
    # 4-char names start at col 13
    assert _format_pdb_atom_name("HG11", "H") == "HG11"
    # 2-char elements like ZN/FE/MG start at col 13
    assert _format_pdb_atom_name("ZN", "ZN") == "ZN  "
    assert _format_pdb_atom_name("CA", "CA") == "CA  "


def test_system_from_pdb_file(tmp_path):
    tmp_file = tmp_path / "test.pdb"
    tmp_file.write_text(
        "ATOM      1  N   SER A   1       0.000   1.000   0.000  1.00  0.00           N  \n"
        "ATOM      2  CA  SER A   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      3  C   SER A   1       1.500   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      4  O   SER A   1       2.000   1.100   0.000  1.00  0.00           O  \n"
        "ATOM      5  H   SER A   1      -0.800   1.500   0.000  1.00  0.00           H  \n"
        "ATOM      6  N   THR A   2       2.800   0.000   0.000  1.00  0.00           N  \n"
        "ATOM      7  CA  THR A   2       3.800   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      8  C   THR A   2       5.300   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      9  O   THR A   2       5.800   1.100   0.000  1.00  0.00           O  \n"
        "ATOM     10  H   THR A   2       2.800  -1.000   0.000  1.00  0.00           H  \n"
        "ATOM     11  N   PHE A   3       6.600   0.000   0.000  1.00  0.00           N  \n"
        "ATOM     12  CA  PHE A   3       7.600   0.000   0.000  1.00  0.00           C  \n"
        "ATOM     13  C   PHE A   3       9.100   0.000   0.000  1.00  0.00           C  \n"
        "ATOM     14  O   PHE A   3       9.600   1.100   0.000  1.00  0.00           O  \n"
        "ATOM     15  H   PHE A   3       6.600  -1.000   0.000  1.00  0.00           H  \n"
        "ATOM      1  N   ALA B   1       0.000   1.000   0.000  1.00  0.00           N  \n"
        "ATOM      2  CA  ALA B   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      3  C   ALA B   1       1.500   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      4  O   ALA B   1       2.000   1.100   0.000  1.00  0.00           O  \n"
        "ATOM      5  H   ALA B   1      -0.800   1.500   0.000  1.00  0.00           H  \n"
        "ATOM      6  N   PRO B   2       2.800   0.000   0.000  1.00  0.00           N  \n"
        "ATOM      7  CA  PRO B   2       3.800   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      8  C   PRO B   2       5.300   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      9  O   PRO B   2       5.800   1.100   0.000  1.00  0.00           O  \n"
        "ATOM     10  HD3 PRO B   2       3.200  -1.200   0.500  1.00  0.00           H  \n"
        "ATOM     11  N   CYS B   3       6.600   0.000   0.000  1.00  0.00           N  \n"
        "ATOM     12  CA  CYS B   3       7.600   0.000   0.000  1.00  0.00           C  \n"
        "ATOM     13  C   CYS B   3       9.100   0.000   0.000  1.00  0.00           C  \n"
        "ATOM     14  O   CYS B   3       9.600   1.100   0.000  1.00  0.00           O  \n"
        "ATOM     15  H   CYS B   3       6.600  -1.000   0.000  1.00  0.00           H  \n"
    )

    system = system_from_pdb_path(tmp_file)

    assert system.chain_ids.shape == (6,)
    assert system.residue_types.shape == (6,)
    assert system.loc_types.shape == (6,)
    assert system.heavy_coordinates.shape == (6, 15, 3)
    assert system.hydrogen_coordinates.shape == (6, 16, 3)
    assert system.heavy_mask.shape == (6,)
    assert system.hydrogen_mask.shape == (6,)

    assert np.array_equal(system.chain_ids, np.array([0, 0, 0, 1, 1, 1], dtype=np.uint32))
    assert np.array_equal(
        system.residue_types,
        np.array(
            [
                RESIDUE_TYPE_ENCODER["SER"],
                RESIDUE_TYPE_ENCODER["THR"],
                RESIDUE_TYPE_ENCODER["PHE"],
                RESIDUE_TYPE_ENCODER["ALA"],
                RESIDUE_TYPE_ENCODER["PRO"],
                RESIDUE_TYPE_ENCODER["CYS"],
            ],
            dtype=np.uint8,
        ),
    )
    assert np.array_equal(
        system.loc_types,
        np.array(
            [
                LOC_TYPE_ENCODER["NTER"],
                LOC_TYPE_ENCODER["MIDDLE"],
                LOC_TYPE_ENCODER["CTER"],
                LOC_TYPE_ENCODER["NTER"],
                LOC_TYPE_ENCODER["MIDDLE"],
                LOC_TYPE_ENCODER["CTER"],
            ],
            dtype=np.uint8,
        ),
    )
    assert np.array_equal(system.heavy_mask, np.ones(6, dtype=bool))
    assert np.array_equal(system.hydrogen_mask, np.ones(6, dtype=bool))

    assert np.allclose(
        system.heavy_coordinates[0, HEAVY_ATOM_TYPE_ENCODER["SER"]["CA"]],
        np.array([0.0, 0.0, 0.0], dtype=np.float32),
    )
    assert np.allclose(
        system.heavy_coordinates[1, HEAVY_ATOM_TYPE_ENCODER["THR"]["CA"]],
        np.array([3.8, 0.0, 0.0], dtype=np.float32),
    )
    assert np.allclose(
        system.heavy_coordinates[2, HEAVY_ATOM_TYPE_ENCODER["PHE"]["CA"]],
        np.array([7.6, 0.0, 0.0], dtype=np.float32),
    )


def test_system_from_pdb_file_with_ter(tmp_path):
    tmp_file = tmp_path / "test.pdb"
    tmp_file.write_text(
        "ATOM      1  N   SER A   1       0.000   1.000   0.000  1.00  0.00           N  \n"
        "ATOM      2  CA  SER A   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      3  C   SER A   1       1.500   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      4  O   SER A   1       2.000   1.100   0.000  1.00  0.00           O  \n"
        "ATOM      5  H   SER A   1      -0.800   1.500   0.000  1.00  0.00           H  \n"
        "ATOM      6  N   THR A   2       2.800   0.000   0.000  1.00  0.00           N  \n"
        "ATOM      7  CA  THR A   2       3.800   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      8  C   THR A   2       5.300   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      9  O   THR A   2       5.800   1.100   0.000  1.00  0.00           O  \n"
        "ATOM     10  H   THR A   2       2.800  -1.000   0.000  1.00  0.00           H  \n"
        "ATOM     11  N   PHE A   3       6.600   0.000   0.000  1.00  0.00           N  \n"
        "ATOM     12  CA  PHE A   3       7.600   0.000   0.000  1.00  0.00           C  \n"
        "ATOM     13  C   PHE A   3       9.100   0.000   0.000  1.00  0.00           C  \n"
        "ATOM     14  O   PHE A   3       9.600   1.100   0.000  1.00  0.00           O  \n"
        "ATOM     15  H   PHE A   3       6.600  -1.000   0.000  1.00  0.00           H  \n"
        "TER\n"
        "ATOM      1  N   ALA B   1       0.000   1.000   0.000  1.00  0.00           N  \n"
        "ATOM      2  CA  ALA B   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      3  C   ALA B   1       1.500   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      4  O   ALA B   1       2.000   1.100   0.000  1.00  0.00           O  \n"
        "ATOM      5  H   ALA B   1      -0.800   1.500   0.000  1.00  0.00           H  \n"
        "ATOM      6  N   PRO B   2       2.800   0.000   0.000  1.00  0.00           N  \n"
        "ATOM      7  CA  PRO B   2       3.800   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      8  C   PRO B   2       5.300   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      9  O   PRO B   2       5.800   1.100   0.000  1.00  0.00           O  \n"
        "ATOM     10  HD3 PRO B   2       3.200  -1.200   0.500  1.00  0.00           H  \n"
        "ATOM     11  N   CYS B   3       6.600   0.000   0.000  1.00  0.00           N  \n"
        "ATOM     12  CA  CYS B   3       7.600   0.000   0.000  1.00  0.00           C  \n"
        "ATOM     13  C   CYS B   3       9.100   0.000   0.000  1.00  0.00           C  \n"
        "ATOM     14  O   CYS B   3       9.600   1.100   0.000  1.00  0.00           O  \n"
        "ATOM     15  H   CYS B   3       6.600  -1.000   0.000  1.00  0.00           H  \n"
        "TER\n"
    )

    system = system_from_pdb_path(tmp_file)
    assert np.array_equal(system.chain_ids, np.array([0, 0, 0, 1, 1, 1], dtype=np.uint32))
    assert np.array_equal(system.heavy_mask, np.ones(6, dtype=bool))
    assert np.array_equal(system.hydrogen_mask, np.ones(6, dtype=bool))


def test_system_from_pdb_file_with_ter_and_same_chain(tmp_path):
    tmp_file = tmp_path / "test.pdb"
    tmp_file.write_text(
        "ATOM      1  N   SER A   1       0.000   1.000   0.000  1.00  0.00           N  \n"
        "ATOM      2  CA  SER A   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      3  C   SER A   1       1.500   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      4  O   SER A   1       2.000   1.100   0.000  1.00  0.00           O  \n"
        "ATOM      5  H   SER A   1      -0.800   1.500   0.000  1.00  0.00           H  \n"
        "ATOM      6  N   THR A   2       2.800   0.000   0.000  1.00  0.00           N  \n"
        "ATOM      7  CA  THR A   2       3.800   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      8  C   THR A   2       5.300   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      9  O   THR A   2       5.800   1.100   0.000  1.00  0.00           O  \n"
        "ATOM     10  H   THR A   2       2.800  -1.000   0.000  1.00  0.00           H  \n"
        "ATOM     11  N   PHE A   3       6.600   0.000   0.000  1.00  0.00           N  \n"
        "ATOM     12  CA  PHE A   3       7.600   0.000   0.000  1.00  0.00           C  \n"
        "ATOM     13  C   PHE A   3       9.100   0.000   0.000  1.00  0.00           C  \n"
        "ATOM     14  O   PHE A   3       9.600   1.100   0.000  1.00  0.00           O  \n"
        "ATOM     15  H   PHE A   3       6.600  -1.000   0.000  1.00  0.00           H  \n"
        "TER\n"
        "ATOM      1  N   ALA A   1       0.000   1.000   0.000  1.00  0.00           N  \n"
        "ATOM      2  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      3  C   ALA A   1       1.500   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      4  O   ALA A   1       2.000   1.100   0.000  1.00  0.00           O  \n"
        "ATOM      5  H   ALA A   1      -0.800   1.500   0.000  1.00  0.00           H  \n"
        "ATOM      6  N   PRO A   2       2.800   0.000   0.000  1.00  0.00           N  \n"
        "ATOM      7  CA  PRO A   2       3.800   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      8  C   PRO A   2       5.300   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      9  O   PRO A   2       5.800   1.100   0.000  1.00  0.00           O  \n"
        "ATOM     10  HD3 PRO A   2       3.200  -1.200   0.500  1.00  0.00           H  \n"
        "ATOM     11  N   CYS A   3       6.600   0.000   0.000  1.00  0.00           N  \n"
        "ATOM     12  CA  CYS A   3       7.600   0.000   0.000  1.00  0.00           C  \n"
        "ATOM     13  C   CYS A   3       9.100   0.000   0.000  1.00  0.00           C  \n"
        "ATOM     14  O   CYS A   3       9.600   1.100   0.000  1.00  0.00           O  \n"
        "ATOM     15  H   CYS A   3       6.600  -1.000   0.000  1.00  0.00           H  \n"
        "TER\n"
    )

    system = system_from_pdb_path(tmp_file)
    assert np.array_equal(system.chain_ids, np.array([0, 0, 0, 1, 1, 1], dtype=np.uint32))
    assert np.array_equal(
        system.loc_types,
        np.array(
            [
                LOC_TYPE_ENCODER["NTER"],
                LOC_TYPE_ENCODER["MIDDLE"],
                LOC_TYPE_ENCODER["CTER"],
                LOC_TYPE_ENCODER["NTER"],
                LOC_TYPE_ENCODER["MIDDLE"],
                LOC_TYPE_ENCODER["CTER"],
            ],
            dtype=np.uint8,
        ),
    )


def test_system_from_cif_file(tmp_path):
    tmp_file = tmp_path / "test.cif"
    tmp_file.write_text(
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
        "_atom_site.pdbx_formal_charge\n"
        "ATOM 1  N N   . SER A 1 1 ?  0.000  1.000  0.000  1.00  0.00 ?\n"
        "ATOM 2  C CA  . SER A 1 1 ?  0.000  0.000  0.000  1.00  0.00 ?\n"
        "ATOM 3  C C   . SER A 1 1 ?  1.500  0.000  0.000  1.00  0.00 ?\n"
        "ATOM 4  O O   . SER A 1 1 ?  2.000  1.100  0.000  1.00  0.00 ?\n"
        "ATOM 5  H H   . SER A 1 1 ? -0.800  1.500  0.000  1.00  0.00 ?\n"
        "ATOM 6  N N   . THR A 1 2 ?  2.800  0.000  0.000  1.00  0.00 ?\n"
        "ATOM 7  C CA  . THR A 1 2 ?  3.800  0.000  0.000  1.00  0.00 ?\n"
        "ATOM 8  C C   . THR A 1 2 ?  5.300  0.000  0.000  1.00  0.00 ?\n"
        "ATOM 9  O O   . THR A 1 2 ?  5.800  1.100  0.000  1.00  0.00 ?\n"
        "ATOM 10 H H   . THR A 1 2 ?  2.800 -1.000  0.000  1.00  0.00 ?\n"
        "ATOM 11 N N   . PHE A 1 3 ?  6.600  0.000  0.000  1.00  0.00 ?\n"
        "ATOM 12 C CA  . PHE A 1 3 ?  7.600  0.000  0.000  1.00  0.00 ?\n"
        "ATOM 13 C C   . PHE A 1 3 ?  9.100  0.000  0.000  1.00  0.00 ?\n"
        "ATOM 14 O O   . PHE A 1 3 ?  9.600  1.100  0.000  1.00  0.00 ?\n"
        "ATOM 15 H H   . PHE A 1 3 ?  6.600 -1.000  0.000  1.00  0.00 ?\n"
        "ATOM 1  N N   . ALA B 2 1 ?  0.000  1.000  0.000  1.00  0.00 ?\n"
        "ATOM 2  C CA  . ALA B 2 1 ?  0.000  0.000  0.000  1.00  0.00 ?\n"
        "ATOM 3  C C   . ALA B 2 1 ?  1.500  0.000  0.000  1.00  0.00 ?\n"
        "ATOM 4  O O   . ALA B 2 1 ?  2.000  1.100  0.000  1.00  0.00 ?\n"
        "ATOM 5  H H   . ALA B 2 1 ? -0.800  1.500  0.000  1.00  0.00 ?\n"
        "ATOM 6  N N   . PRO B 2 2 ?  2.800  0.000  0.000  1.00  0.00 ?\n"
        "ATOM 7  C CA  . PRO B 2 2 ?  3.800  0.000  0.000  1.00  0.00 ?\n"
        "ATOM 8  C C   . PRO B 2 2 ?  5.300  0.000  0.000  1.00  0.00 ?\n"
        "ATOM 9  O O   . PRO B 2 2 ?  5.800  1.100  0.000  1.00  0.00 ?\n"
        "ATOM 10 H HD3 . PRO B 2 2 ?  3.200 -1.200  0.500  1.00  0.00 ?\n"
        "ATOM 11 N N   . CYS B 2 3 ?  6.600  0.000  0.000  1.00  0.00 ?\n"
        "ATOM 12 C CA  . CYS B 2 3 ?  7.600  0.000  0.000  1.00  0.00 ?\n"
        "ATOM 13 C C   . CYS B 2 3 ?  9.100  0.000  0.000  1.00  0.00 ?\n"
        "ATOM 14 O O   . CYS B 2 3 ?  9.600  1.100  0.000  1.00  0.00 ?\n"
        "ATOM 15 H H   . CYS B 2 3 ?  6.600 -1.000  0.000  1.00  0.00 ?\n"
    )

    system = system_from_cif_path(tmp_file)
    assert np.array_equal(system.chain_ids, np.array([0, 0, 0, 1, 1, 1], dtype=np.uint32))
    assert np.array_equal(system.heavy_mask, np.ones(6, dtype=bool))
    assert np.array_equal(system.hydrogen_mask, np.ones(6, dtype=bool))
    assert np.allclose(
        system.heavy_coordinates[1, HEAVY_ATOM_TYPE_ENCODER["THR"]["CA"]],
        np.array([3.8, 0.0, 0.0], dtype=np.float32),
    )


def test_system_from_pdb_partially_complete(tmp_path):
    tmp_file = tmp_path / "test.pdb"
    tmp_file.write_text(
        "ATOM      1  N   GLY A   1      -1.278   1.972 -11.848\n"
        "ATOM      2  CA  GLY A   1      -1.859   0.751 -12.495\n"
        "ATOM      3  C   GLY A   1      -2.011  -0.290 -11.414\n"
        "ATOM      4  O   GLY A   1      -2.955  -0.209 -10.611\n"
        "ATOM      8 HA2  GLY A   1      -1.246   0.416 -13.210\n"
        "ATOM      9 HA3  GLY A   1      -2.751   0.965 -12.893\n"
        "ATOM     10  N   TRP A   2      -1.091  -1.212 -11.350\n"
        "ATOM     11  CA  TRP A   2      -1.168  -2.279 -10.380\n"
        "ATOM     12  C   TRP A   2      -0.710  -1.801  -8.991\n"
        "ATOM     13  O   TRP A   2      -0.886  -2.531  -8.014\n"
        "ATOM     14  CB  TRP A   2      -0.535  -3.589 -10.928\n"
        "ATOM     15  CG  TRP A   2      -1.286  -4.177 -12.112\n"
        "ATOM     16 CD1  TRP A   2      -2.440  -3.705 -12.675\n"
        "ATOM     17 NE1  TRP A   2      -2.871  -4.513 -13.704\n"
        "ATOM     18 CE2  TRP A   2      -1.992  -5.575 -13.836\n"
        "ATOM     19 CZ2  TRP A   2      -2.014  -6.660 -14.713\n"
        "ATOM     20 CH2  TRP A   2      -0.995  -7.553 -14.619\n"
        "ATOM     21 CZ3  TRP A   2       0.058  -7.408 -13.683\n"
        "ATOM     22 CE3  TRP A   2       0.073  -6.331 -12.793\n"
        "ATOM     23 CD2  TRP A   2      -0.951  -5.390 -12.846\n"
        "ATOM     24  H   TRP A   2      -0.318  -1.179 -11.983\n"
        "ATOM     25  HA  TRP A   2      -2.140  -2.488 -10.275\n"
        "ATOM     26 HB2  TRP A   2       0.402  -3.391 -11.215\n"
        "ATOM     27 HB3  TRP A   2      -0.524  -4.266 -10.193\n"
        "ATOM     28 HD1  TRP A   2      -2.912  -2.876 -12.376\n"
        "ATOM     29 HE1  TRP A   2      -3.685  -4.359 -14.263\n"
        "ATOM     30 HE3  TRP A   2       0.792  -6.204 -12.109\n"
        "ATOM     31 HZ2  TRP A   2      -2.732  -6.788 -15.397\n"
        "ATOM     32 HZ3  TRP A   2       0.794  -8.085 -13.646\n"
        "ATOM     33 HH2  TRP A   2      -1.005  -8.323 -15.256\n"
        "ATOM    294  N   ALA A   3      -0.100  -0.600  -8.900\n"
        "ATOM    295  CA  ALA A   3       0.350  -0.100  -7.600\n"
        "ATOM    296  C   ALA A   3      -0.500   1.000  -7.000\n"
        "ATOM    297  O   ALA A   3      -0.100   1.700  -6.100\n"
        "ATOM    299  CB  ALA A   3       0.450  -1.200  -6.600\n"
        "ATOM    300  H   ALA A   3       0.100  -0.100  -9.700\n"
        "ATOM    301  HA  ALA A   3       1.300   0.300  -7.800\n"
        "ATOM    302 HB1  ALA A   3       0.900  -0.800  -5.700\n"
        "ATOM    303 HB2  ALA A   3       1.000  -2.000  -7.000\n"
        "ATOM    304 HB3  ALA A   3      -0.500  -1.600  -6.300\n"
        "TER\n"
        "ATOM      1  N   GLY B   1      -1.278   1.972 -11.848\n"
        "ATOM      2  CA  GLY B   1      -1.859   0.751 -12.495\n"
        "ATOM      3  C   GLY B   1      -2.011  -0.290 -11.414\n"
        "ATOM      4  O   GLY B   1      -2.955  -0.209 -10.611\n"
        "ATOM      5  H1  GLY B   1      -1.891   2.306 -11.133\n"
        "ATOM      6  H2  GLY B   1      -0.392   1.742 -11.444\n"
        "ATOM      7  H3  GLY B   1      -1.155   2.685 -12.538\n"
        "ATOM      8 HA2  GLY B   1      -1.246   0.416 -13.210\n"
        "ATOM      9 HA3  GLY B   1      -2.751   0.965 -12.893\n"
        "ATOM     10  N   TRP B   2      -1.091  -1.212 -11.350\n"
        "ATOM     11  CA  TRP B   2      -1.168  -2.279 -10.380\n"
        "ATOM     12  C   TRP B   2      -0.710  -1.801  -8.991\n"
        "ATOM     13  O   TRP B   2      -0.886  -2.531  -8.014\n"
        "ATOM     14  CB  TRP B   2      -0.535  -3.589 -10.928\n"
        "ATOM     15  CG  TRP B   2      -1.286  -4.177 -12.112\n"
        "ATOM     16 CD1  TRP B   2      -2.440  -3.705 -12.675\n"
        "ATOM     18 CE2  TRP B   2      -1.992  -5.575 -13.836\n"
        "ATOM     19 CZ2  TRP B   2      -2.014  -6.660 -14.713\n"
        "ATOM     20 CH2  TRP B   2      -0.995  -7.553 -14.619\n"
        "ATOM     21 CZ3  TRP B   2       0.058  -7.408 -13.683\n"
        "ATOM     22 CE3  TRP B   2       0.073  -6.331 -12.793\n"
        "ATOM     23 CD2  TRP B   2      -0.951  -5.390 -12.846\n"
        "ATOM     24  H   TRP B   2      -0.318  -1.179 -11.983\n"
        "ATOM     25  HA  TRP B   2      -2.140  -2.488 -10.275\n"
        "ATOM     26 HB2  TRP B   2       0.402  -3.391 -11.215\n"
        "ATOM     27 HB3  TRP B   2      -0.524  -4.266 -10.193\n"
        "ATOM     28 HD1  TRP B   2      -2.912  -2.876 -12.376\n"
        "ATOM     30 HE3  TRP B   2       0.792  -6.204 -12.109\n"
        "ATOM     31 HZ2  TRP B   2      -2.732  -6.788 -15.397\n"
        "ATOM     32 HZ3  TRP B   2       0.794  -8.085 -13.646\n"
        "ATOM     33 HH2  TRP B   2      -1.005  -8.323 -15.256\n"
        "ATOM    294  N   ALA B   3      -0.100  -0.600  -8.900\n"
        "ATOM    295  CA  ALA B   3       0.350  -0.100  -7.600\n"
        "ATOM    296  C   ALA B   3      -0.500   1.000  -7.000\n"
        "ATOM    297  O   ALA B   3      -0.100   1.700  -6.100\n"
        "ATOM    298 OXT  ALA B   3      -1.600   1.200  -7.500\n"
        "ATOM    299  CB  ALA B   3       0.450  -1.200  -6.600\n"
        "ATOM    300  H   ALA B   3       0.100  -0.100  -9.700\n"
        "ATOM    301  HA  ALA B   3       1.300   0.300  -7.800\n"
        "ATOM    302 HB1  ALA B   3       0.900  -0.800  -5.700\n"
        "ATOM    303 HB2  ALA B   3       1.000  -2.000  -7.000\n"
        "ATOM    304 HB3  ALA B   3      -0.500  -1.600  -6.300\n"
        "TER\n"
    )

    system = system_from_pdb_path(tmp_file)
    assert np.array_equal(system.chain_ids, np.array([0, 0, 0, 1, 1, 1], dtype=np.uint32))
    # Residue 2 (ALA A 3, CTER) lacks only OXT -> heavy_mask[2] MUST stay False (no heavy destruction!)
    assert np.array_equal(system.heavy_mask, np.array([False, False, False, False, True, False]))
    assert np.array_equal(system.hydrogen_mask, np.array([True, False, False, False, True, False]))
    assert np.allclose(
        system.hydrogen_coordinates[3, HYDROGEN_ATOM_TYPE_ENCODER["GLY"]["H1"]],
        np.array([-1.891, 2.306, -11.133], dtype=np.float32),
    )
    assert np.allclose(
        system.hydrogen_coordinates[5, HYDROGEN_ATOM_TYPE_ENCODER["ALA"]["HB1"]],
        np.array([0.900, -0.800, -5.700], dtype=np.float32),
    )


def test_system_from_pdb_with_one_atom_residues(tmp_path):
    tmp_file = tmp_path / "test.pdb"
    tmp_file.write_text(
        "ATOM      1 CA   ARG A   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "TER\n"
        "ATOM      2 CA   TYR B   1       2.000   0.000   0.000  1.00  0.00           C  \n"
        "TER\n"
        "ATOM      3 CA   TYR C   1      -2.000   0.000   0.000  1.00  0.00           C  \n"
        "TER\n"
        "ATOM      4 CA   TYR D   1       0.000  -2.000   0.000  1.00  0.00           C  \n"
        "TER\n"
        "ATOM      5 CA   TYR E   1       0.000   0.000   2.000  1.00  0.00           C  \n"
        "TER\n"
        "ATOM      6 CA   TYR F   1       0.000   0.000  -2.000  1.00  0.00           C  \n"
        "TER\n"
        "END\n"
    )

    system = system_from_pdb_path(tmp_file)
    assert np.array_equal(system.chain_ids, np.array([0, 1, 2, 3, 4, 5], dtype=np.uint32))
    assert np.array_equal(
        system.loc_types, np.full((6,), LOC_TYPE_ENCODER["NTER"] | LOC_TYPE_ENCODER["CTER"], dtype=np.uint8)
    )
    assert np.isnan(system.heavy_coordinates[0, HEAVY_ATOM_TYPE_ENCODER["ARG"]["N"]]).all()


def test_cif_rcsb_group_pdb_mse_and_hetatm(tmp_path):
    cif_file = tmp_path / "rcsb.cif"
    cif_file.write_text(
        "data_1TST\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n"
        "_atom_site.B_iso_or_equiv\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.auth_comp_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_atom_id\n"
        "_atom_site.pdbx_PDB_model_num\n"
        "ATOM   1 C CA . ALA A 1 ? 0.0 0.0 0.0 1.0 10.0 10 ALA X CA 1\n"
        "HETATM 2 C CA . MSE A 2 ? 3.8 0.0 0.0 1.0 10.0 11 MSE X CA 1\n"
        "HETATM 3 SE SE . MSE A 2 ? 4.5 1.5 0.0 1.0 10.0 11 MSE X SE 1\n"
        "HETATM 4 ZN ZN . ZN  B . ? 20.0 0.0 0.0 1.0 5.0 101 ZN X ZN 1\n"
        "HETATM 5 O O . HOH C . ? 25.0 0.0 0.0 1.0 5.0 201 HOH X O 1\n"
    )
    system = system_from_cif_path(cif_file)
    assert len(system) == 2
    assert list(system.residue_types) == [RESIDUE_TYPE_ENCODER["ALA"], RESIDUE_TYPE_ENCODER["MET"]]
    assert list(system.chain_names) == ["X", "X"]
    assert list(system.residue_numbers) == [10, 11]
    assert np.allclose(
        system.heavy_coordinates[1, HEAVY_ATOM_TYPE_ENCODER["MET"]["SD"]],
        [4.5, 1.5, 0.0],
    )
    assert system.hetatm_records is not None
    assert [r.res_name for r in system.hetatm_records] == ["ZN", "HOH"]
    assert system.hetatm_coordinates.shape == (2, 3)


def test_altloc_selection_pdb_and_cif(tmp_path):
    pdb_file = tmp_path / "altloc.pdb"
    pdb_file.write_text(
        "ATOM      1  CA BALA A   1       9.000   0.000   0.000  0.50  0.00           C  \n"
        "ATOM      2  CA AALA A   1       1.000   0.000   0.000  0.50  0.00           C  \n"
        "ATOM      3  CB BALA A   2       8.000   0.000   0.000  0.50  0.00           C  \n"
        "ATOM      4  CA  ALA A   2       4.500   0.000   0.000  1.00  0.00           C  \n"
        "HETATM    5  O  BHOH A 100      12.000   0.000   0.000  0.50  0.00           O  \n"
        "HETATM    6  O  AHOH A 100      10.000   0.000   0.000  0.50  0.00           O  \n"
    )
    system = system_from_pdb_path(pdb_file)
    # 'A' preferred over 'B' for res 0 CA; fallback 'B' kept for res 1 CB
    assert np.allclose(system.heavy_coordinates[0, 1], [1.0, 0.0, 0.0])
    assert np.allclose(system.heavy_coordinates[1, 5], [8.0, 0.0, 0.0])
    assert system.hetatm_records is not None and len(system.hetatm_records) == 1
    assert system.hetatm_records[0].alt_loc == "A"
    assert np.allclose(system.hetatm_coordinates[0], [10.0, 0.0, 0.0])


def test_insertion_codes_roundtrip(tmp_path):
    pdb_in = tmp_path / "ins.pdb"
    pdb_in.write_text(
        "ATOM      1  CA  ALA A  10       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      2  CA  GLY A  10A      3.800   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      3  CA  SER A  10B      7.600   0.000   0.000  1.00  0.00           C  \n"
    )
    sys1 = system_from_pdb_path(pdb_in)
    assert len(sys1) == 3
    assert list(sys1.residue_numbers) == [10, 10, 10]
    assert list(sys1.insertion_codes) == [" ", "A", "B"]

    pdb_out = tmp_path / "ins_out.pdb"
    write_pdb_from_system(pdb_out, sys1)
    sys2 = system_from_pdb_path(pdb_out)
    assert len(sys2) == 3
    assert list(sys2.insertion_codes) == [" ", "A", "B"]

    cif_out = tmp_path / "ins_out.cif"
    write_cif_from_system(cif_out, sys1)
    sys3 = system_from_cif_path(cif_out)
    assert len(sys3) == 3
    assert [c.strip() for c in sys3.insertion_codes] == ["", "A", "B"]


def test_multimodel_first_only_and_warning(tmp_path, caplog):
    logger = logging.getLogger("cgback.test.multimodel")
    pdb_file = tmp_path / "multi.pdb"
    pdb_file.write_text(
        "MODEL        1\n"
        "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C  \n"
        "ENDMDL\n"
        "MODEL        2\n"
        "ATOM      1  CA  GLY A   1      99.000  99.000  99.000  1.00  0.00           C  \n"
        "ENDMDL\n"
    )
    with caplog.at_level(logging.WARNING, logger="cgback.test.multimodel"):
        sys_pdb = system_from_pdb_path(pdb_file, logger=logger)
    assert len(sys_pdb) == 1
    assert sys_pdb.residue_types[0] == RESIDUE_TYPE_ENCODER["ALA"]
    assert np.allclose(sys_pdb.heavy_coordinates[0, 1], [1.0, 2.0, 3.0])
    assert "only the first MODEL was parsed" in caplog.text

    caplog.clear()
    cif_file = tmp_path / "multi.cif"
    cif_file.write_text(
        "data_\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.pdbx_PDB_model_num\n"
        "ATOM CA ALA A 1 1.0 2.0 3.0 1\n"
        "ATOM CA GLY A 1 99.0 99.0 99.0 2\n"
    )
    with caplog.at_level(logging.WARNING, logger="cgback.test.multimodel"):
        sys_cif = system_from_cif_path(cif_file, logger=logger)
    assert len(sys_cif) == 1
    assert sys_cif.residue_types[0] == RESIDUE_TYPE_ENCODER["ALA"]
    assert "only the first model" in caplog.text


def test_single_residue_chain_boundaries_and_ca_chain_break(tmp_path):
    pdb_file = tmp_path / "breaks.pdb"
    pdb_file.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      2  CA  GLY A   5      10.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      3  CA  SER B   1      20.000   0.000   0.000  1.00  0.00           C  \n"
    )
    system = system_from_pdb_path(pdb_file)
    assert list(system.chain_ids) == [0, 1, 2]
    assert list(system.loc_types) == [0b11, 0b11, 0b11]
    assert list(system.ter_after_residue) == [True, True, True]

    out_pdb = tmp_path / "breaks_out.pdb"
    write_pdb_from_system(out_pdb, system)
    lines = out_pdb.read_text(encoding="utf-8").splitlines()
    assert lines.count("TER") == 3


def test_residue_and_atom_aliases(tmp_path):
    pdb_file = tmp_path / "aliases.pdb"
    pdb_file.write_text(
        "ATOM      1  CA  CYX A   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      2  CA  ASH A   2       3.800   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      3  CA  GLH A   3       7.600   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      4  CA  LYN A   4      11.400   0.000   0.000  1.00  0.00           C  \n"
        "HETATM    5  CA  MSE A   5      15.200   0.000   0.000  1.00  0.00           C  \n"
        "HETATM    6  SE  MSE A   5      16.000   1.000   0.000  1.00  0.00          SE  \n"
        "ATOM      7  CA  HSD A   6      19.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      8  CA  HIP A   7      22.800   0.000   0.000  1.00  0.00           C  \n"
    )
    system = system_from_pdb_path(pdb_file)
    assert list(system.residue_types) == [
        RESIDUE_TYPE_ENCODER["CYS"],
        RESIDUE_TYPE_ENCODER["ASP"],
        RESIDUE_TYPE_ENCODER["GLU"],
        RESIDUE_TYPE_ENCODER["LYS"],
        RESIDUE_TYPE_ENCODER["MET"],
        RESIDUE_TYPE_ENCODER["HIS"],
        RESIDUE_TYPE_ENCODER["HIS"],
    ]
    assert np.allclose(
        system.heavy_coordinates[4, HEAVY_ATOM_TYPE_ENCODER["MET"]["SD"]],
        [16.0, 1.0, 0.0],
    )


def test_cryst1_and_hetatm_passthrough_and_excludes_h(tmp_path):
    pdb_in = tmp_path / "cryst_het.pdb"
    cryst_line = "CRYST1   50.000   60.000   70.000  90.00  90.00  90.00 P 1           1"
    pdb_in.write_text(
        f"{cryst_line}\n"
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "HETATM    2  O   HOH A 501       5.000   6.000   7.000  1.00 12.34           O  \n"
        "HETATM    3  H1  HOH A 501       5.500   6.500   7.000  1.00 12.34           H  \n"
    )
    sys1 = system_from_pdb_path(pdb_in)
    assert sys1.cryst1 == cryst_line
    assert sys1.hetatm_records is not None and len(sys1.hetatm_records) == 2
    assert sys1.hetatm_coordinates is not None and sys1.hetatm_coordinates.shape == (1, 3)
    assert np.allclose(sys1.hetatm_coordinates[0], [5.0, 6.0, 7.0])

    pdb_out = tmp_path / "cryst_het_out.pdb"
    write_pdb_from_system(pdb_out, sys1)
    out_text = pdb_out.read_text(encoding="utf-8")
    assert cryst_line in out_text
    assert "HETATM" in out_text
    sys2 = system_from_pdb_path(pdb_out)
    assert sys2.cryst1 == cryst_line
    assert sys2.hetatm_records is not None and len(sys2.hetatm_records) == 2

    cif_out = tmp_path / "cryst_het_out.cif"
    write_cif_from_system(cif_out, sys1)
    cif_text = cif_out.read_text(encoding="utf-8")
    assert "HETATM" in cif_text
    # Polymer ATOM line should have occupancy 1.00
    atom_lines = [line for line in cif_text.splitlines() if line.startswith("ATOM")]
    assert len(atom_lines) == 1
    assert "  1.00  0.00  " in atom_lines[0]
    assert "data_cgback" in cif_text
    # CRYST1 box round-trips via mmCIF _cell.* tags
    assert "_cell.length_a" in cif_text
    sys_cif_rt = system_from_cif_path(cif_out)
    assert sys_cif_rt.cryst1 is not None
    assert sys_cif_rt.box_vectors is not None
    assert np.allclose(np.diag(sys_cif_rt.box_vectors), [50.0, 60.0, 70.0], atol=1e-2)


def test_pdb_resnum_hybrid36_and_intermediate_path(tmp_path):
    assert _format_pdb_resnum(42) == "  42"
    assert _format_pdb_resnum(-100) == "-100"
    assert _format_pdb_resnum(10000) == "A000"
    assert _format_pdb_resnum(10001) == "A001"

    assert make_intermediate_path("dir/out.pdb", "#1-SAMPLING") == Path("dir/out_#1-SAMPLING.pdb")
    assert make_intermediate_path("dir/out.pdb.gz", "#1-SAMPLING") == Path("dir/out_#1-SAMPLING.pdb.gz")
    assert make_intermediate_path("dir/out.pdb", "") == Path("dir/out.pdb")


def test_empty_inputs_return_zero_residues(tmp_path):
    empty_pdb = tmp_path / "empty.pdb"
    empty_pdb.write_text("REMARK empty file\nEND\n")
    assert len(system_from_pdb_path(empty_pdb)) == 0

    empty_cif = tmp_path / "empty.cif"
    empty_cif.write_text("data_empty\n")
    assert len(system_from_cif_path(empty_cif)) == 0


def test_parser_does_not_import_multiprocessing():
    source = inspect.getsource(parser_mod)
    assert "multiprocessing" not in source
    assert "Pool" not in source


def test_cif_prime_atom_names_roundtrip_and_quoting(tmp_path):
    # 1. Direct parsing of unquoted O5'/C1', double-quoted "O5'", and single-quoted 'multi word'
    cif_in = tmp_path / "prime_hetatm.cif"
    cif_in.write_text(
        "data_prime\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n"
        "_atom_site.B_iso_or_equiv\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.auth_comp_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_atom_id\n"
        "_atom_site.pdbx_PDB_model_num\n"
        "ATOM   1 C CA  . ALA A 1 ? 0.0 0.0 0.0 1.0 0.0 1 ALA A CA 1\n"
        "HETATM 2 O O5' . ATP B . ? 10.0 20.0 30.0 1.0 0.0 101 ATP B O5' 1\n"
        "HETATM 3 C \"C1'\" . ATP B . ? 11.0 21.0 31.0 1.0 0.0 101 ATP B \"C1'\" 1\n"
        "HETATM 4 N 'N A' . ATP B . ? 12.0 22.0 32.0 1.0 0.0 101 ATP B 'N A' 1\n"
    )
    sys_parsed = system_from_cif_path(cif_in)
    assert len(sys_parsed) == 1
    assert sys_parsed.hetatm_records is not None
    assert [r.atom_name for r in sys_parsed.hetatm_records] == ["O5'", "C1'", "N A"]
    assert sys_parsed.hetatm_coordinates is not None
    assert np.allclose(
        sys_parsed.hetatm_coordinates,
        [[10.0, 20.0, 30.0], [11.0, 21.0, 31.0], [12.0, 22.0, 32.0]],
    )

    # 2. Round-trip write_cif_from_system -> system_from_cif_path preserves prime/quoted HETATMs
    cif_out = tmp_path / "prime_roundtrip.cif"
    write_cif_from_system(cif_out, sys_parsed)
    written_text = cif_out.read_text(encoding="utf-8")
    assert '"O5\'"' in written_text
    assert '"C1\'"' in written_text
    assert '"N A"' in written_text

    sys_rt = system_from_cif_path(cif_out)
    assert sys_rt.hetatm_records is not None
    assert [r.atom_name for r in sys_rt.hetatm_records] == ["O5'", "C1'", "N A"]
    assert sys_rt.hetatm_coordinates is not None
    assert np.allclose(
        sys_rt.hetatm_coordinates,
        [[10.0, 20.0, 30.0], [11.0, 21.0, 31.0], [12.0, 22.0, 32.0]],
        atol=1e-4,
    )


def test_write_pdb_atom_serial_wraps_at_99999(tmp_path):
    arg_type = RESIDUE_TYPE_ENCODER["ARG"]
    n_heavy = len(HEAVY_ATOM_TYPE_ENCODER["ARG"])
    n_hydro = len(HYDROGEN_ATOM_TYPE_ENCODER["ARG"])
    atoms_per_res = n_heavy + n_hydro
    n_res = (100001 // atoms_per_res) + 1
    heavy = np.full((n_res, 15, 3), np.nan, dtype=np.float32)
    hydro = np.full((n_res, 16, 3), np.nan, dtype=np.float32)
    heavy[:, :n_heavy, :] = 0.0
    hydro[:, :n_hydro, :] = 0.0
    sys_large = System(
        chain_ids=np.zeros(n_res, dtype=np.uint32),
        residue_types=np.full(n_res, arg_type, dtype=np.uint8),
        loc_types=np.full(n_res, LOC_TYPE_ENCODER["MIDDLE"], dtype=np.uint8),
        heavy_coordinates=heavy,
        hydrogen_coordinates=hydro,
        heavy_mask=np.zeros(n_res, dtype=bool),
        hydrogen_mask=np.zeros(n_res, dtype=bool),
        hetatm_records=[
            HetatmRecord(
                atom_name="O",
                alt_loc=" ",
                res_name="HOH",
                chain_name="A",
                res_num=1,
                ins_code=" ",
                x=1.0,
                y=2.0,
                z=3.0,
            )
        ],
    )
    out_pdb = tmp_path / "serial_wrap.pdb"
    write_pdb_from_system(out_pdb, sys_large)
    lines = out_pdb.read_text(encoding="utf-8").splitlines()
    atom_lines = [line for line in lines if line.startswith("ATOM  ")]
    het_lines = [line for line in lines if line.startswith("HETATM")]
    assert len(atom_lines) == n_res * atoms_per_res
    assert atom_lines[99998][6:11] == "99999"
    assert atom_lines[99999][6:11] == "A0000"
    assert atom_lines[100000][6:11] == "A0001"
    expected_het_serial = _format_pdb_serial(len(atom_lines))
    assert het_lines[0][6:11] == expected_het_serial

    # Hybrid-36 5-char serial round-trip including lowercase and overflow wrap
    assert _format_pdb_serial(99998) == "99999"
    assert _format_pdb_serial(99999) == "A0000"
    assert _format_pdb_serial(100000) == "A0001"
    lower_start = 99999 + 26 * (36**4)
    assert _format_pdb_serial(lower_start) == "a0000"
    assert _parse_pdb_int("99999") == 99999
    assert _parse_pdb_int("A0000") == 100000
    assert _parse_pdb_int("A0001") == 100001
    assert _parse_pdb_int("G0000") == 100000 + 6 * (36**4)
    assert _parse_pdb_int("a0000") == 100000 + 26 * (36**4)


def test_multimodel_pdb_without_endmdl_parses_first_only_and_warns(tmp_path, caplog):
    logger = logging.getLogger("cgback.test.no_endmdl")
    pdb_file = tmp_path / "no_endmdl.pdb"
    pdb_file.write_text(
        "MODEL        1\n"
        "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C  \n"
        "MODEL        2\n"
        "ATOM      1  CA  GLY A   1      99.000  99.000  99.000  1.00  0.00           C  \n"
        "END\n"
    )
    with caplog.at_level(logging.WARNING, logger="cgback.test.no_endmdl"):
        system = system_from_pdb_path(pdb_file, logger=logger)
    assert len(system) == 1
    assert system.residue_types[0] == RESIDUE_TYPE_ENCODER["ALA"]
    assert np.allclose(system.heavy_coordinates[0, 1], [1.0, 2.0, 3.0])
    assert "only the first MODEL was parsed" in caplog.text


def test_non_protein_atom_passthrough_bfactors_digit_h_and_cyx_mask(tmp_path):
    """Non-protein ATOMs (DNA/caps/solvent) pass through as obstacles; B-factors, 1HB, CYX work."""
    pdb_in = tmp_path / "complex.pdb"
    pdb_in.write_text(
        "ATOM      1  CH3 ACE A   0      -4.000   0.000   0.000  1.00 50.00           C  \n"
        "ATOM      2  N   ALA A   1      -1.200   0.000   0.000  0.80 92.50           N  \n"
        "ATOM      3  CA  ALA A   1       0.000   0.000   0.000  0.80 95.10           C  \n"
        "ATOM      4  C   ALA A   1       1.500   0.000   0.000  0.80 91.00           C  \n"
        "ATOM      5  O   ALA A   1       2.000   1.100   0.000  0.80 88.20           O  \n"
        "ATOM      6  CB  ALA A   1       0.000  -1.500   0.000  0.80 85.00           C  \n"
        "ATOM      7 1H   ALA A   1      -1.800   0.500   0.000  0.80 80.00           H  \n"
        "ATOM      8 2H   ALA A   1      -1.800  -0.500   0.000  0.80 80.00           H  \n"
        "ATOM      9 3H   ALA A   1      -1.500   0.000   0.900  0.80 80.00           H  \n"
        "ATOM     10  HA  ALA A   1       0.000   0.600   0.800  0.80 80.00           H  \n"
        "ATOM     11 1HB  ALA A   1       0.900  -1.800   0.000  0.80 80.00           H  \n"
        "ATOM     12 2HB  ALA A   1      -0.500  -1.800   0.800  0.80 80.00           H  \n"
        "ATOM     13 3HB  ALA A   1      -0.500  -1.800  -0.800  0.80 80.00           H  \n"
        "ATOM     14  N   CYX A   2       2.800   0.000   0.000  1.00 90.00           N  \n"
        "ATOM     15  CA  CYX A   2       3.800   0.000   0.000  1.00 90.00           C  \n"
        "ATOM     16  C   CYX A   2       5.300   0.000   0.000  1.00 90.00           C  \n"
        "ATOM     17  O   CYX A   2       5.800   1.100   0.000  1.00 90.00           O  \n"
        "ATOM     18  CB  CYX A   2       3.800  -1.500   0.000  1.00 90.00           C  \n"
        "ATOM     19  SG  CYX A   2       3.800  -3.000   0.000  1.00 90.00           S  \n"
        "ATOM     20  H   CYX A   2       2.800  -1.000   0.000  1.00 90.00           H  \n"
        "ATOM     21  HA  CYX A   2       3.800   0.600   0.800  1.00 90.00           H  \n"
        "ATOM     22  HB2 CYX A   2       2.900  -1.800   0.500  1.00 90.00           H  \n"
        "ATOM     23  HB3 CYX A   2       4.700  -1.800   0.500  1.00 90.00           H  \n"
        "ATOM     24  N   CYX A   3       6.600   0.000   0.000  1.00 90.00           N  \n"
        "ATOM     25  CA  CYX A   3       7.600   0.000   0.000  1.00 90.00           C  \n"
        "ATOM     26  C   CYX A   3       9.100   0.000   0.000  1.00 90.00           C  \n"
        "ATOM     27  O   CYX A   3       9.600   1.100   0.000  1.00 90.00           O  \n"
        "ATOM     28  CB  CYX A   3       7.600  -1.500   0.000  1.00 90.00           C  \n"
        "ATOM     29  SG  CYX A   3       5.830  -3.000   0.000  1.00 90.00           S  \n"
        "ATOM     30  H   CYX A   3       6.600  -1.000   0.000  1.00 90.00           H  \n"
        "ATOM     31  HA  CYX A   3       7.600   0.600   0.800  1.00 90.00           H  \n"
        "ATOM     32  HB2 CYX A   3       6.900  -1.800   0.500  1.00 90.00           H  \n"
        "ATOM     33  HB3 CYX A   3       8.500  -1.800   0.500  1.00 90.00           H  \n"
        "TER\n"
        "ATOM     34  P   DA  D   1      20.000  20.000  20.000  1.00 40.00           P  \n"
    )
    sys_c = system_from_pdb_path(pdb_in)
    assert len(sys_c) == 3
    # ALA digit-prefixed hydrogens 1H/2H/3H/1HB/2HB/3HB parsed -> hydrogen_mask[0] == False
    assert sys_c.hydrogen_mask[0] is np.bool_(False)
    # Disulfide CYX pair (SG-SG = 2.03 A) lacks HG -> hydrogen_mask[1,2] == False
    assert sys_c.hydrogen_mask[1] is np.bool_(False)
    assert sys_c.hydrogen_mask[2] is np.bool_(False)
    assert sys_c.protonation_states is not None
    assert list(sys_c.protonation_states) == ["", "CYX", "CYX"]
    # Protein B-factors & occupancies preserved
    assert sys_c.heavy_b_factors is not None
    assert np.isclose(sys_c.heavy_b_factors[0, 1], 95.10, atol=1e-2)
    assert sys_c.heavy_occupancies is not None
    assert np.isclose(sys_c.heavy_occupancies[0, 1], 0.80, atol=1e-2)
    # ACE cap and DA DNA nucleotide preserved as ATOM passthrough records & obstacles
    assert sys_c.hetatm_records is not None
    assert [(r.record_type, r.res_name, r.atom_name) for r in sys_c.hetatm_records] == [
        ("ATOM", "ACE", "CH3"),
        ("ATOM", "DA", "P"),
    ]
    assert sys_c.hetatm_coordinates is not None and sys_c.hetatm_coordinates.shape == (2, 3)

    # Round-trip preserves ATOM record_type for ACE/DA and protein B-factor 95.10
    pdb_out = tmp_path / "complex_out.pdb"
    write_pdb_from_system(pdb_out, sys_c)
    text = pdb_out.read_text(encoding="utf-8")
    assert "95.10" in text
    assert any(line.startswith("ATOM  ") and "ACE" in line for line in text.splitlines())
    assert any(line.startswith("ATOM  ") and " DA " in line for line in text.splitlines())


def test_gzip_multimodel_chain_break_cutoff_and_cif_wrapped_multiline(tmp_path):
    # 1. Configurable chain_break_cutoff (0.0 disables stretched CGMD splitting)
    stretched = tmp_path / "stretched.pdb"
    stretched.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      2  CA  GLY A   2       6.000   0.000   0.000  1.00  0.00           C  \n"
    )
    sys_split = system_from_pdb_path(stretched, chain_break_cutoff=4.5)
    assert list(sys_split.chain_ids) == [0, 1]
    sys_joined = system_from_pdb_path(stretched, chain_break_cutoff=0.0)
    assert list(sys_joined.chain_ids) == [0, 0]

    # 2. Multi-MODEL PDB.GZ and CIF.GZ round-trip
    f1 = sys_joined.clone()
    f2 = sys_joined.clone()
    f2.heavy_coordinates[:, 1, 0] += 2.0

    pdb_gz = tmp_path / "traj.pdb.gz"
    write_pdb_models(pdb_gz, [f1, f2])
    with gzip.open(pdb_gz, "rt", encoding="utf-8") as fh:
        raw_pdb = fh.read()
    assert "MODEL        1" in raw_pdb and "MODEL        2" in raw_pdb
    loaded_pdb = systems_from_pdb_path(pdb_gz, all_models=True, chain_break_cutoff=0.0)
    assert len(loaded_pdb) == 2
    assert np.allclose(loaded_pdb[1].heavy_coordinates[:, 1, 0], [2.0, 8.0])

    cif_gz = tmp_path / "traj.cif.gz"
    write_cif_models(cif_gz, [f1, f2])
    loaded_cif = systems_from_cif_path(cif_gz, all_models=True, chain_break_cutoff=0.0)
    assert len(loaded_cif) == 2
    assert np.allclose(loaded_cif[1].heavy_coordinates[:, 1, 0], [2.0, 8.0])

    # 3. mmCIF wrapped multi-line rows & semicolon text block & distinct label_asym_id
    wrapped_cif = tmp_path / "wrapped.cif"
    wrapped_cif.write_text(
        "data_wrapped\n"
        "_struct.title\n"
        ";Multi-line\n"
        "semicolon comment block\n"
        ";\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "ATOM CA ALA A 1\n"
        "  0.0 0.0 0.0\n"
        "ATOM CA GLY A 2\n"
        "  3.8 0.0 0.0\n"
    )
    sys_w = system_from_cif_path(wrapped_cif)
    assert len(sys_w) == 2
    assert np.allclose(sys_w.heavy_coordinates[1, 1], [3.8, 0.0, 0.0])


def _full_backbone_and_sidechain_pdb_lines(
    res_name: str,
    chain: str,
    res_num: int,
    *,
    x_offset: float,
    include_h: list[str],
    extra_heavy: dict[str, tuple[float, float, float]] | None = None,
) -> list[str]:
    canon = parser_mod.ALTERNATIVE_RESIDUE_NAME.get(res_name, res_name)
    he = HEAVY_ATOM_TYPE_ENCODER[canon]
    lines: list[str] = []
    base = np.array([x_offset, 0.0, 0.0], dtype=float)
    heavy_pts: dict[str, tuple[float, float, float]] = {
        "N": (base[0] - 1.45, 0.0, 0.0),
        "CA": (base[0], 0.0, 0.0),
        "C": (base[0] + 0.5, 1.4, 0.0),
        "O": (base[0] + 1.7, 1.6, 0.0),
    }
    sc_idx = 0
    for atom_name in he:
        if atom_name in ("N", "CA", "C", "O", "OXT"):
            continue
        sc_idx += 1
        heavy_pts[atom_name] = (
            base[0] + 0.4 * sc_idx,
            -1.1 * ((sc_idx % 3) + 1),
            0.9 * (((sc_idx + 1) % 2) * 2 - 1),
        )
    if extra_heavy:
        heavy_pts.update(extra_heavy)
    for atom_name, (x, y, z) in heavy_pts.items():
        lines.append(
            f"ATOM      1 {_format_pdb_atom_name(atom_name, atom_name[0])} {res_name:<3} {chain}{res_num:>4}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {atom_name[0]}  "
        )
    for h_idx, h_name in enumerate(include_h):
        lines.append(
            f"ATOM      1 {_format_pdb_atom_name(h_name, 'H')} {res_name:<3} {chain}{res_num:>4}    "
            f"{base[0] + 0.1 * h_idx:8.3f}{2.0 + 0.1 * h_idx:8.3f}{0.5:8.3f}  1.00  0.00           H  "
        )
    return lines


def test_ash_glh_roundtrip_mask_and_placement(tmp_path):
    # A1: ASH (HD2) and GLH (HE2) vs canonical ASP/GLU
    lines: list[str] = []
    # Res 0 (NTER): ASH missing HD2 -> hydrogen_mask[0] == True
    lines.extend(
        _full_backbone_and_sidechain_pdb_lines(
            "ASH",
            "A",
            1,
            x_offset=0.0,
            include_h=["H1", "H2", "H3", "HA", "HB2", "HB3"],
            extra_heavy={
                "CB": (0.0, -1.5, 0.0),
                "CG": (1.52, -1.5, 0.0),
                "OD1": (2.14, -0.42, 0.0),
                "OD2": (2.14, -2.58, 0.0),
            },
        )
    )
    # Res 1 (MIDDLE): GLH with HE2 present -> hydrogen_mask[1] == False
    lines.extend(
        _full_backbone_and_sidechain_pdb_lines(
            "GLH",
            "A",
            2,
            x_offset=3.8,
            include_h=["H", "HA", "HB2", "HB3", "HG2", "HG3", "HE2"],
            extra_heavy={
                "CB": (3.8, -1.5, 0.0),
                "CG": (5.3, -1.5, 0.0),
                "CD": (6.82, -1.5, 0.0),
                "OE1": (7.44, -0.42, 0.0),
                "OE2": (7.44, -2.58, 0.0),
            },
        )
    )
    # Res 2 (MIDDLE): canonical ASP without HD2 -> hydrogen_mask[2] == False
    lines.extend(
        _full_backbone_and_sidechain_pdb_lines(
            "ASP", "A", 3, x_offset=7.6, include_h=["H", "HA", "HB2", "HB3"]
        )
    )
    # Res 3 (CTER): canonical GLU without HE2 -> hydrogen_mask[3] == False
    lines.extend(
        _full_backbone_and_sidechain_pdb_lines(
            "GLU", "A", 4, x_offset=11.4, include_h=["H", "HA", "HB2", "HB3", "HG2", "HG3"]
        )
    )
    pdb_in = tmp_path / "ash_glh.pdb"
    pdb_in.write_text("\n".join(lines) + "\nTER\nEND\n", encoding="utf-8")

    sys1 = system_from_pdb_path(pdb_in)
    assert list(sys1.protonation_states) == ["ASH", "GLH", "", ""]
    assert list(sys1.heavy_mask) == [False, False, False, False]
    assert list(sys1.hydrogen_mask) == [True, False, False, False]

    # Place hydrogens -> places HD2 on ASH (0) at 0.96 A without modifying GLH (1) or ASP/GLU (2/3)
    orig_glh_he2 = sys1.hydrogen_coordinates[1, HYDROGEN_ATOM_TYPE_ENCODER["GLU"]["HE2"]].copy()
    update_hydrogen_coordinates(sys1)
    asp_h = HYDROGEN_ATOM_TYPE_ENCODER["ASP"]
    glu_h = HYDROGEN_ATOM_TYPE_ENCODER["GLU"]
    assert np.isfinite(sys1.hydrogen_coordinates[0, asp_h["HD2"]]).all()
    assert np.isclose(
        np.linalg.norm(
            sys1.hydrogen_coordinates[0, asp_h["HD2"]]
            - sys1.heavy_coordinates[0, HEAVY_ATOM_TYPE_ENCODER["ASP"]["OD2"]]
        ),
        0.96,
        atol=1e-5,
    )
    assert np.allclose(sys1.hydrogen_coordinates[1, glu_h["HE2"]], orig_glh_he2, atol=1e-5)
    assert np.isnan(sys1.hydrogen_coordinates[2, asp_h["HD2"]]).all()
    assert np.isnan(sys1.hydrogen_coordinates[3, glu_h["HE2"]]).all()

    # Round-trip PDB and mmCIF preserve ASH/GLH and HD2/HE2 while ASP/GLU omit them
    pdb_out = tmp_path / "ash_glh_out.pdb"
    write_pdb_from_system(pdb_out, sys1)
    sys_pdb_rt = system_from_pdb_path(pdb_out)
    assert list(sys_pdb_rt.protonation_states) == ["ASH", "GLH", "", ""]
    assert list(sys_pdb_rt.hydrogen_mask) == [False, False, False, False]
    assert np.isfinite(sys_pdb_rt.hydrogen_coordinates[0, asp_h["HD2"]]).all()
    assert np.isnan(sys_pdb_rt.hydrogen_coordinates[2, asp_h["HD2"]]).all()

    cif_out = tmp_path / "ash_glh_out.cif"
    write_cif_from_system(cif_out, sys1)
    sys_cif_rt = system_from_cif_path(cif_out)
    assert list(sys_cif_rt.protonation_states) == ["ASH", "GLH", "", ""]
    assert list(sys_cif_rt.hydrogen_mask) == [False, False, False, False]
    assert np.isfinite(sys_cif_rt.hydrogen_coordinates[1, glu_h["HE2"]]).all()
    assert np.isnan(sys_cif_rt.hydrogen_coordinates[3, glu_h["HE2"]]).all()


def test_protonation_states_mask_preservation_and_output_roundtrip(tmp_path):
    # A2: Complete CYM, LYN, HID, HIE, and HIP (incomplete vs complete)
    lines: list[str] = []
    # Res 0 (NTER): complete CYM (no HG)
    lines.extend(
        _full_backbone_and_sidechain_pdb_lines(
            "CYM", "A", 1, x_offset=0.0, include_h=["H1", "H2", "H3", "HA", "HB2", "HB3"]
        )
    )
    # Res 1 (MIDDLE): complete LYN (no HZ3)
    lines.extend(
        _full_backbone_and_sidechain_pdb_lines(
            "LYN",
            "A",
            2,
            x_offset=3.8,
            include_h=[
                "H", "HA", "HB2", "HB3", "HG2", "HG3", "HD2", "HD3", "HE2", "HE3", "HZ1", "HZ2"
            ],
        )
    )
    # Res 2 (MIDDLE): complete HID (only HD1)
    lines.extend(
        _full_backbone_and_sidechain_pdb_lines(
            "HID", "A", 3, x_offset=7.6, include_h=["H", "HA", "HB2", "HB3", "HD1", "HE1", "HD2"]
        )
    )
    # Res 3 (MIDDLE): complete HIE (only HE2)
    lines.extend(
        _full_backbone_and_sidechain_pdb_lines(
            "HIE", "A", 4, x_offset=11.4, include_h=["H", "HA", "HB2", "HB3", "HE1", "HD2", "HE2"]
        )
    )
    # Res 4 (MIDDLE): HIP missing HE2 -> hydrogen_mask[4] == True
    lines.extend(
        _full_backbone_and_sidechain_pdb_lines(
            "HIP", "A", 5, x_offset=15.2, include_h=["H", "HA", "HB2", "HB3", "HD1", "HE1", "HD2"]
        )
    )
    # Res 5 (CTER): complete HIP (both HD1 and HE2) -> hydrogen_mask[5] == False
    lines.extend(
        _full_backbone_and_sidechain_pdb_lines(
            "HIP",
            "A",
            6,
            x_offset=19.0,
            include_h=["H", "HA", "HB2", "HB3", "HD1", "HE1", "HD2", "HE2"],
        )
    )

    pdb_in = tmp_path / "prot_states.pdb"
    pdb_in.write_text("\n".join(lines) + "\nTER\nEND\n", encoding="utf-8")

    sys1 = system_from_pdb_path(pdb_in)
    assert list(sys1.protonation_states) == ["CYM", "LYN", "HID", "HIE", "HIP", "HIP"]
    assert list(sys1.heavy_mask) == [False] * 6
    assert list(sys1.hydrogen_mask) == [False, False, False, False, True, False]

    # Updating hydrogens only updates res 4 (missing HE2); experimental coords on 0,1,2,3,5 stay exact
    orig_cym_hb2 = sys1.hydrogen_coordinates[0, HYDROGEN_ATOM_TYPE_ENCODER["CYS"]["HB2"]].copy()
    orig_lyn_hz2 = sys1.hydrogen_coordinates[1, HYDROGEN_ATOM_TYPE_ENCODER["LYS"]["HZ2"]].copy()
    orig_hip_he2 = sys1.hydrogen_coordinates[5, HYDROGEN_ATOM_TYPE_ENCODER["HIS"]["HE2"]].copy()
    update_hydrogen_coordinates(sys1)
    assert np.allclose(sys1.hydrogen_coordinates[0, HYDROGEN_ATOM_TYPE_ENCODER["CYS"]["HB2"]], orig_cym_hb2)
    assert np.allclose(sys1.hydrogen_coordinates[1, HYDROGEN_ATOM_TYPE_ENCODER["LYS"]["HZ2"]], orig_lyn_hz2)
    assert np.allclose(sys1.hydrogen_coordinates[5, HYDROGEN_ATOM_TYPE_ENCODER["HIS"]["HE2"]], orig_hip_he2)
    assert np.isfinite(sys1.hydrogen_coordinates[4, HYDROGEN_ATOM_TYPE_ENCODER["HIS"]["HD1"]]).all()
    assert np.isfinite(sys1.hydrogen_coordinates[4, HYDROGEN_ATOM_TYPE_ENCODER["HIS"]["HE2"]]).all()

    # PDB and mmCIF outputs preserve protonated residue names
    pdb_text = sys1.to_pdb_string()
    for name in ("CYM", "LYN", "HID", "HIE", "HIP"):
        assert f" {name} " in pdb_text

    cif_out = tmp_path / "prot_states.cif"
    write_cif_from_system(cif_out, sys1)
    sys_cif = system_from_cif_path(cif_out)
    assert list(sys_cif.protonation_states) == ["CYM", "LYN", "HID", "HIE", "HIP", "HIP"]
    assert list(sys_cif.hydrogen_mask) == [False] * 6


def test_cif_unique_label_asym_id_for_hetatm_and_water(tmp_path):
    # A6: HETATM ZN and HOH on auth_asym_id='A' must NOT share label_asym_id with polymer chain 'A'
    sys_het = System(
        chain_ids=np.array([0], dtype=np.uint32),
        residue_types=np.array([RESIDUE_TYPE_ENCODER["ALA"]], dtype=np.uint8),
        loc_types=np.array([0b11], dtype=np.uint8),
        heavy_coordinates=np.full((1, 15, 3), np.nan, dtype=np.float32),
        hydrogen_coordinates=np.full((1, 16, 3), np.nan, dtype=np.float32),
        heavy_mask=np.array([False], dtype=bool),
        hydrogen_mask=np.array([False], dtype=bool),
        chain_names=np.array(["A"], dtype=object),
        residue_numbers=np.array([1], dtype=np.int32),
        hetatm_records=[
            HetatmRecord("ZN", " ", "ZN", "A", 101, " ", 10.0, 0.0, 0.0, element="ZN"),
            HetatmRecord("O", " ", "HOH", "A", 201, " ", 20.0, 0.0, 0.0, element="O"),
            HetatmRecord("H1", " ", "HOH", "A", 201, " ", 20.8, 0.0, 0.0, element="H"),
        ],
    )
    sys_het.heavy_coordinates[0, 1] = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    cif_text = sys_het.to_cif_string()
    atom_label_asym = set()
    het_label_asym: list[tuple[str, str, str]] = []
    for line in cif_text.splitlines():
        toks = line.split()
        if line.startswith("ATOM  "):
            atom_label_asym.add(toks[6])
        elif line.startswith("HETATM"):
            het_label_asym.append((toks[5], toks[6], toks[23]))  # comp_id, label_asym_id, auth_asym_id

    assert atom_label_asym == {"A"}
    assert len(het_label_asym) == 3
    for _comp, lbl, auth in het_label_asym:
        assert auth == "A"
        assert lbl not in atom_label_asym
    # ZN and HOH get distinct non-polymer label_asym_ids, while HOH O and H1 share one
    assert het_label_asym[0][1] != het_label_asym[1][1]
    assert het_label_asym[1][1] == het_label_asym[2][1]

    cif_path = tmp_path / "unique_asym.cif"
    cif_path.write_text(cif_text, encoding="utf-8")
    rt = system_from_cif_path(cif_path)
    assert len(rt) == 1
    assert rt.hetatm_records is not None and len(rt.hetatm_records) == 3


def test_passthrough_atom_ordering_and_ter_boundaries(tmp_path):
    # A8: ACE A 0 -> ALA A 1 -> TER -> DA D 1 -> TER -> GLY B 1 -> TER
    pdb_1 = tmp_path / "seg1.pdb"
    pdb_1.write_text(
        "ATOM      1  CH3 ACE A   0      -4.000   0.000   0.000  1.00 50.00           C  \n"
        "ATOM      2  CA  ALA A   1       0.000   0.000   0.000  1.00 50.00           C  \n"
        "TER\n"
        "ATOM      3  P   DA  D   1      20.000   0.000   0.000  1.00 40.00           P  \n"
        "TER\n"
        "ATOM      4  CA  GLY B   1      40.000   0.000   0.000  1.00 50.00           C  \n"
        "TER\n"
        "HETATM    5  ZN  ZN  Z 501      60.000   0.000   0.000  1.00 10.00          ZN  \n"
        "END\n"
    )
    sys1 = system_from_pdb_path(pdb_1)
    out1 = sys1.to_pdb_string()
    lines1 = out1.splitlines()
    tags1 = [
        line.split()[3] if (line.startswith("ATOM  ") or line.startswith("HETATM")) else line
        for line in lines1
        if line.startswith(("ATOM  ", "HETATM", "TER"))
    ]
    assert tags1 == ["ACE", "ALA", "TER", "DA", "TER", "GLY", "TER", "ZN"]

    # Case 2: ALA A 1 -> NME A 2 -> TER -> GLY B 1 -> TER must NOT emit spurious mid-chain TER
    pdb_2 = tmp_path / "seg2.pdb"
    pdb_2.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 50.00           C  \n"
        "ATOM      2  C   NME A   2       2.000   0.000   0.000  1.00 50.00           C  \n"
        "TER\n"
        "ATOM      3  CA  GLY B   1      40.000   0.000   0.000  1.00 50.00           C  \n"
        "TER\n"
        "END\n"
    )
    sys2 = system_from_pdb_path(pdb_2)
    out2 = sys2.to_pdb_string()
    tags2 = [
        line.split()[3] if (line.startswith("ATOM  ") or line.startswith("HETATM")) else line
        for line in out2.splitlines()
        if line.startswith(("ATOM  ", "HETATM", "TER"))
    ]
    assert tags2 == ["ALA", "NME", "TER", "GLY", "TER"]

    # Case 3: Trailing ATOM passthrough anchored at len(system) respects ter_before/ter_after before HETATM
    pdb_3 = tmp_path / "seg3.pdb"
    pdb_3.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 50.00           C  \n"
        "TER\n"
        "ATOM      2  P   DA  D   1      20.000   0.000   0.000  1.00 40.00           P  \n"
        "TER\n"
        "HETATM    3  ZN  ZN  Z 501      60.000   0.000   0.000  1.00 10.00          ZN  \n"
        "END\n"
    )
    sys3 = system_from_pdb_path(pdb_3)
    tags3 = [
        line.split()[3] if (line.startswith("ATOM  ") or line.startswith("HETATM")) else line
        for line in sys3.to_pdb_string().splitlines()
        if line.startswith(("ATOM  ", "HETATM", "TER"))
    ]
    assert tags3 == ["ALA", "TER", "DA", "TER", "ZN"]

    # Case 4: Multi-segment mmCIF -> to_pdb_string() preserves order & TER boundaries
    cif_in = tmp_path / "seg.cif"
    cif_in.write_text(
        "data_seg\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.auth_asym_id\n"
        "ATOM 1 C CH3 ACE A 0 -4.0 0.0 0.0 A\n"
        "ATOM 2 C CA  ALA A 1  0.0 0.0 0.0 A\n"
        "ATOM 3 P P   DA  D 1 20.0 0.0 0.0 D\n"
        "ATOM 4 C CA  GLY B 1 40.0 0.0 0.0 B\n"
    )
    sys_cif = system_from_cif_path(cif_in)
    tags_cif = [
        line.split()[3] if (line.startswith("ATOM  ") or line.startswith("HETATM")) else line
        for line in sys_cif.to_pdb_string().splitlines()
        if line.startswith(("ATOM  ", "HETATM", "TER"))
    ]
    assert tags_cif == ["ACE", "ALA", "TER", "DA", "TER", "GLY", "TER"]


def test_long_hetatm_resname_clamped_to_3_chars_in_pdb(tmp_path, caplog):
    # A9: 4+/5-char residue names (POPC, LIG5C) parsed from mmCIF write valid 80-col PDB lines
    cif_in = tmp_path / "long_resname.cif"
    cif_in.write_text(
        "data_long\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "ATOM   1 C CA  ALA   A 1  0.000  0.000  0.000\n"
        "HETATM 2 P P   POPC  B . 10.000 20.000 30.000\n"
        "HETATM 3 N N   POPC  B . 11.000 21.000 31.000\n"
        "HETATM 4 C C1  LIG5C C . 40.000 50.000 60.000\n"
    )
    sys_in = system_from_cif_path(cif_in)
    pdb_out = tmp_path / "long_resname.pdb"
    with caplog.at_level(logging.WARNING, logger="cgback.parser"):
        write_pdb_from_system(pdb_out, sys_in)

    assert caplog.text.count("'POPC'") == 1
    assert caplog.text.count("'LIG5C'") == 1

    lines = pdb_out.read_text(encoding="utf-8").splitlines()
    het_lines = [line for line in lines if line.startswith("HETATM")]
    assert len(het_lines) == 3
    for hline in het_lines:
        assert len(hline) == 80
        assert hline[17:20] in ("POP", "LIG")

    # Re-parse without InputFileError and preserve coordinates
    rt = system_from_pdb_path(pdb_out)
    assert rt.hetatm_records is not None and len(rt.hetatm_records) == 3
    assert np.allclose(rt.hetatm_coordinates, [[10.0, 20.0, 30.0], [11.0, 21.0, 31.0], [40.0, 50.0, 60.0]])


def test_nter_cap_on_subsequent_chain_no_spurious_ter(tmp_path):
    # Regression for P1: N-terminal passthrough ATOM cap on subsequent chains must not get split by TER
    def _tags(pdb_text: str) -> list[str]:
        return [
            line.split()[3] if (line.startswith("ATOM  ") or line.startswith("HETATM")) else line
            for line in pdb_text.splitlines()
            if line.startswith(("ATOM  ", "HETATM", "TER"))
        ]

    # 1. PDB round-trip: ALA A 1 -> TER -> ACE B 0 -> GLY B 1 -> TER
    pdb_ter = tmp_path / "ace_b_ter.pdb"
    pdb_ter.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 50.00           C  \n"
        "TER\n"
        "ATOM      2  CH3 ACE B   0      36.000   0.000   0.000  1.00 50.00           C  \n"
        "ATOM      3  CA  GLY B   1      40.000   0.000   0.000  1.00 50.00           C  \n"
        "TER\n"
        "END\n",
        encoding="utf-8",
    )
    assert _tags(system_from_pdb_path(pdb_ter).to_pdb_string()) == ["ALA", "TER", "ACE", "GLY", "TER"]

    # 2. PDB without TER between chains: ALA A 1 -> ACE B 0 -> GLY B 1
    pdb_no_ter = tmp_path / "ace_b_noter.pdb"
    pdb_no_ter.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 50.00           C  \n"
        "ATOM      2  CH3 ACE B   0      36.000   0.000   0.000  1.00 50.00           C  \n"
        "ATOM      3  CA  GLY B   1      40.000   0.000   0.000  1.00 50.00           C  \n"
        "END\n",
        encoding="utf-8",
    )
    assert _tags(system_from_pdb_path(pdb_no_ter).to_pdb_string()) == ["ALA", "TER", "ACE", "GLY", "TER"]

    # 3. mmCIF-to-PDB: ALA A 1 -> NME A 2 -> ACE B 0 -> GLY B 1
    cif_caps = tmp_path / "nme_ace.cif"
    cif_caps.write_text(
        "data_caps\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.auth_asym_id\n"
        "ATOM 1 C CA  ALA A 1  0.0 0.0 0.0 A\n"
        "ATOM 2 C C   NME A 2  2.0 0.0 0.0 A\n"
        "ATOM 3 C CH3 ACE B 0 36.0 0.0 0.0 B\n"
        "ATOM 4 C CA  GLY B 1 40.0 0.0 0.0 B\n",
        encoding="utf-8",
    )
    assert _tags(system_from_cif_path(cif_caps).to_pdb_string()) == [
        "ALA",
        "NME",
        "TER",
        "ACE",
        "GLY",
        "TER",
    ]


def test_bug03_blank_element_hydrogens_and_bug11_bug18_determine_hydrogen_mask(tmp_path):
    from cgback.parser import determine_hydrogen_mask
    from cgback.topology import detect_terminal_caps

    # BUG-03: Blank-element HG, 1HG, HE on polymer ATOMs kept; HETATM HG stays heavy obstacle
    pdb = tmp_path / "blank_elem_h.pdb"
    pdb.write_text(
        "ATOM      1  N   CYS A   1       0.000   0.000   0.000  1.00  0.00              \n"
        "ATOM      2  CA  CYS A   1       1.450   0.000   0.000  1.00  0.00              \n"
        "ATOM      3  C   CYS A   1       2.000   1.400   0.000  1.00  0.00              \n"
        "ATOM      4  O   CYS A   1       1.300   2.400   0.000  1.00  0.00              \n"
        "ATOM      5  CB  CYS A   1       1.900  -0.700   1.200  1.00  0.00              \n"
        "ATOM      6  SG  CYS A   1       1.900  -2.500   1.200  1.00  0.00              \n"
        "ATOM      7  HG  CYS A   1       1.900  -2.900   2.400  1.00  0.00              \n"
        "ATOM      8  N   ARG A   2       3.300   1.400   0.000  1.00  0.00              \n"
        "ATOM      9  CA  ARG A   2       4.000   2.600   0.000  1.00  0.00              \n"
        "ATOM     10  HE  ARG A   2       5.000   4.000   0.000  1.00  0.00              \n"
        "HETATM   11  HG  HG  Z 501      20.000  20.000  20.000  1.00  0.00              \n"
        "END\n",
        encoding="utf-8",
    )
    sys_h = system_from_pdb_path(pdb)
    assert np.isfinite(sys_h.hydrogen_coordinates[0, HYDROGEN_ATOM_TYPE_ENCODER["CYS"]["HG"]]).all()
    assert np.isfinite(sys_h.hydrogen_coordinates[1, HYDROGEN_ATOM_TYPE_ENCODER["ARG"]["HE"]]).all()
    assert sys_h.hetatm_records is not None and len(sys_h.hetatm_records) == 1
    assert sys_h.hetatm_records[0].atom_name == "HG"

    # BUG-11: determine_hydrogen_mask with protonation_states ignores CYM partner for disulfide HG stripping
    cys_t = RESIDUE_TYPE_ENCODER["CYS"]
    sg_slot = HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]
    hg_slot = HYDROGEN_ATOM_TYPE_ENCODER["CYS"]["HG"]
    heavy2 = np.full((2, 15, 3), np.nan, dtype=np.float32)
    heavy2[0, sg_slot] = [0.0, 0.0, 0.0]
    heavy2[1, sg_slot] = [2.03, 0.0, 0.0]
    hydro2 = np.zeros((2, 16, 3), dtype=np.float32)  # all finite
    # Without CYM tag, CYS 0 and CYS 1 form a disulfide -> HG not required, mask False even if HG NaN
    hydro2[0, hg_slot] = np.nan
    m_cym = determine_hydrogen_mask(
        np.array([cys_t, cys_t], dtype=np.uint8),
        np.array([LOC_TYPE_ENCODER["NTER"], LOC_TYPE_ENCODER["CTER"]], dtype=np.uint8),
        hydro2,
        heavy_coordinates=heavy2,
        protonation_states=np.array(["", "CYM"], dtype=object),
    )
    assert bool(m_cym[0]) is True  # CYS 0 still needs HG when partner 1 is CYM

    # BUG-18: determine_hydrogen_mask with terminal_caps requires single H (not H1/H2/H3) on ACE-capped NTER
    ala_h = HYDROGEN_ATOM_TYPE_ENCODER["ALA"]
    hydro1 = np.zeros((1, 16, 3), dtype=np.float32)
    hydro1[0, ala_h["H2"]] = np.nan
    hydro1[0, ala_h["H3"]] = np.nan
    sys_cap = System(
        chain_ids=np.array([0], dtype=np.uint32),
        residue_types=np.array([RESIDUE_TYPE_ENCODER["ALA"]], dtype=np.uint8),
        loc_types=np.array([LOC_TYPE_ENCODER["NTER"] | LOC_TYPE_ENCODER["CTER"]], dtype=np.uint8),
        heavy_coordinates=np.array([[[0.0, 0.0, 0.0], [1.45, 0.0, 0.0], [2.0, 1.4, 0.0], *([[np.nan] * 3] * 12)]], dtype=np.float32),
        hydrogen_coordinates=hydro1,
        heavy_mask=np.zeros(1, dtype=bool),
        hydrogen_mask=np.zeros(1, dtype=bool),
        chain_names=np.array(["A"], dtype=object),
        hetatm_records=[HetatmRecord("C", " ", "ACE", "A", 0, " ", -1.33, 0.0, 0.0, record_type="ATOM", before_residue_idx=0)],
        hetatm_coordinates=np.array([[-1.33, 0.0, 0.0]], dtype=np.float32),
    )
    caps = detect_terminal_caps(sys_cap)
    m_cap = determine_hydrogen_mask(
        sys_cap.residue_types, sys_cap.loc_types, sys_cap.hydrogen_coordinates, terminal_caps=caps
    )
    assert bool(m_cap[0]) is False


def test_bug09_cif_quoting_bug19_passthrough_bug27_case_bug28_multiblock(tmp_path):
    from cgback.parser import _format_cif_field

    # BUG-09: Reserved CIF tokens must be quoted
    assert _format_cif_field("") == "."
    assert _format_cif_field(".") in ("'.'", '"."')
    assert _format_cif_field("?") in ("'?'", '"?"')
    assert _format_cif_field("#1") in ("'#1'", '"#1"')
    assert _format_cif_field("_tag") in ("'_tag'", '"_tag"')
    assert _format_cif_field("loop_") in ("'loop_'", '"loop_"')
    assert _format_cif_field("data_foo") in ("'data_foo'", '"data_foo"')
    assert _format_cif_field("save_bar") in ("'save_bar'", '"save_bar"')
    both_quotes = _format_cif_field("a'b\"c")
    assert ("'" in both_quotes or '"' in both_quotes) and "a'b\"c" in both_quotes

    # Round-trip chain '#', atom '#1', and '.' chain via CIF
    sys_q = System(
        chain_ids=np.array([0], dtype=np.uint32),
        residue_types=np.array([RESIDUE_TYPE_ENCODER["GLY"]], dtype=np.uint8),
        loc_types=np.array([0b11], dtype=np.uint8),
        heavy_coordinates=np.array([[[0.0, 0.0, 0.0], [1.45, 0.0, 0.0], [2.0, 1.4, 0.0], [1.3, 2.4, 0.0], *([[np.nan] * 3] * 11)]], dtype=np.float32),
        hydrogen_coordinates=np.full((1, 16, 3), np.nan, dtype=np.float32),
        heavy_mask=np.zeros(1, dtype=bool),
        hydrogen_mask=np.ones(1, dtype=bool),
        chain_names=np.array(["#"], dtype=object),
        hetatm_records=[HetatmRecord("#1", " ", "LIG", "?", 1, " ", 10.0, 0.0, 0.0, element="C")],
        hetatm_coordinates=np.array([[10.0, 0.0, 0.0]], dtype=np.float32),
    )
    cif_q = tmp_path / "quoted.cif"
    write_cif_from_system(cif_q, sys_q)
    rt_q = system_from_cif_path(cif_q)
    assert rt_q.chain_names is not None and rt_q.chain_names[0] == "#"
    assert rt_q.hetatm_records is not None
    assert rt_q.hetatm_records[0].atom_name == "#1"
    assert rt_q.hetatm_records[0].chain_name == "?"

    # BUG-19: PDB -> mmCIF preserves inline passthrough ATOM positions, TER breaks, and repeated chains
    pdb_p = tmp_path / "inline_pass.pdb"
    pdb_p.write_text(
        "ATOM      1  CH3 ACE A   0      -4.000   0.000   0.000  1.00 50.00           C  \n"
        "ATOM      2  CA  ALA A   1       0.000   0.000   0.000  1.00 50.00           C  \n"
        "TER\n"
        "ATOM      3  CA  GLY A   1      20.000   0.000   0.000  1.00 50.00           C  \n"
        "ATOM      4  P   DA  D   1      40.000   0.000   0.000  1.00 40.00           P  \n"
        "END\n",
        encoding="utf-8",
    )
    sys_p = system_from_pdb_path(pdb_p)
    cif_p = tmp_path / "inline_pass.cif"
    write_cif_from_system(cif_p, sys_p)
    rt_p = system_from_cif_path(cif_p)
    assert len(rt_p) == 2
    assert rt_p.num_chains == 2
    assert rt_p.hetatm_records is not None
    assert [r.res_name for r in rt_p.hetatm_records] == ["ACE", "DA"]
    assert rt_p.hetatm_records[0].before_residue_idx == 0
    assert rt_p.hetatm_records[1].before_residue_idx == 2

    # BUG-27: Uppercase/mixed-case mmCIF keywords & tags
    cif_upper = tmp_path / "upper.cif"
    cif_upper.write_text(
        "DATA_UPPER\n"
        "_CELL.LENGTH_A 50.123(4)\n"
        "_CELL.LENGTH_B 50.000\n"
        "_CELL.LENGTH_C 50.000\n"
        "_CELL.ANGLE_ALPHA 90.00\n"
        "_CELL.ANGLE_BETA 90.00\n"
        "_CELL.ANGLE_GAMMA 90.00\n"
        "_CELL.Z_PDB inf\n"
        "LOOP_\n"
        "_ATOM_SITE.GROUP_PDB\n"
        "_ATOM_SITE.ID\n"
        "_ATOM_SITE.TYPE_SYMBOL\n"
        "_ATOM_SITE.LABEL_ATOM_ID\n"
        "_ATOM_SITE.LABEL_COMP_ID\n"
        "_ATOM_SITE.LABEL_ASYM_ID\n"
        "_ATOM_SITE.LABEL_SEQ_ID\n"
        "_ATOM_SITE.CARTN_X\n"
        "_ATOM_SITE.CARTN_Y\n"
        "_ATOM_SITE.CARTN_Z\n"
        "ATOM 1 C CA ALA A 1 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    sys_u = system_from_cif_path(cif_upper)
    assert len(sys_u) == 1 and sys_u.cryst1 is not None and "50.123" in sys_u.cryst1  # BUG-26 + BUG-27 + RE-10 ESD

    # BUG-28: Multiple data_ blocks sharing pdbx_PDB_model_num remain separate models
    cif_blocks = tmp_path / "blocks.cif"
    cif_blocks.write_text(
        "data_b1\n"
        "loop_\n"
        "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        "_atom_site.pdbx_PDB_model_num\n"
        "ATOM 1 C CA ALA A 1 0.0 0.0 0.0 1\n"
        "data_b2\n"
        "loop_\n"
        "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        "_atom_site.pdbx_PDB_model_num\n"
        "ATOM 1 C CA GLY A 1 5.0 0.0 0.0 1\n",
        encoding="utf-8",
    )
    models_all = systems_from_cif_path(cif_blocks, all_models=True)
    models_one = systems_from_cif_path(cif_blocks, all_models=False)
    assert len(models_all) == 2 and len(models_all[0]) == 1 and len(models_all[1]) == 1
    assert len(models_one) == 1 and models_one[0].sequence == "A"


def test_bug10_bug24_bug25_bug26_bug29_bug40_bug41_bug43_bug45_re10_re11(tmp_path, caplog):
    from cgback.exceptions import InputFileError, OutputFormatError

    # BUG-10: Corrupt/truncated .pdb.gz & .cif.gz raise InputFileError
    bad_pdb_gz = tmp_path / "bad.pdb.gz"
    bad_pdb_gz.write_bytes(b"not-a-gzip")
    with pytest.raises(InputFileError):
        system_from_pdb_path(bad_pdb_gz)

    trunc_cif_gz = tmp_path / "trunc.cif.gz"
    raw_gz = gzip.compress(b"data_x\nloop_\n_atom_site.group_PDB\nATOM\n")
    trunc_cif_gz.write_bytes(raw_gz[: len(raw_gz) - 6])
    with pytest.raises(InputFileError):
        system_from_cif_path(trunc_cif_gz)

    # BUG-24: PDB fixed-width overflow (> 8 chars) raises OutputFormatError; large valid coords fit 80 cols
    sys_big = System.from_ca_coords(np.array([[100000.0, -9999.0, 0.0]], dtype=np.float32), "A")
    sys_big.heavy_b_factors = np.full((1, 15), 1234.5, dtype=np.float32)
    sys_big.heavy_occupancies = np.full((1, 15), 100.0, dtype=np.float32)
    pdb_big = tmp_path / "big.pdb"
    write_pdb_from_system(pdb_big, sys_big)
    pdb_str = pdb_big.read_text(encoding="utf-8")
    assert all(len(ln) == 80 for ln in pdb_str.splitlines() if ln.startswith("ATOM  "))
    with caplog.at_level(logging.WARNING, logger="cgback.test.big_coord"):
        rt_big = system_from_pdb_path(pdb_big, logger=logging.getLogger("cgback.test.big_coord"))
    assert np.isclose(rt_big.heavy_coordinates[0, 1, 0], 100000.0, atol=1.0)
    assert "float32" in caplog.text.lower() or "magnitude" in caplog.text.lower()  # RE-11 large coord warning
    sys_oob = System.from_ca_coords(np.array([[1e9, 0.0, 0.0]], dtype=np.float32), "A")
    with pytest.raises(OutputFormatError):
        write_pdb_from_system(tmp_path / "oob.pdb", sys_oob)

    # BUG-25: NaN/Inf rejected in PDB & CIF parsers and HetatmRecord writers
    nan_pdb = tmp_path / "nan.pdb"
    nan_pdb.write_text("ATOM      1  CA  ALA A   1         nan   0.000   0.000  1.00  0.00           C  \n")
    with pytest.raises(InputFileError):
        system_from_pdb_path(nan_pdb)
    nan_cif = tmp_path / "nan.cif"
    nan_cif.write_text(
        "data_x\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        "ATOM CA ALA A ? 0.0 0.0\n"
    )
    with pytest.raises(InputFileError):
        system_from_cif_path(nan_cif)
    sys_nan_het = System.from_ca_coords(np.array([[0.0, 0.0, 0.0]], dtype=np.float32), "A")
    sys_nan_het.hetatm_records = [HetatmRecord("ZN", " ", "ZN", "Z", 1, " ", float("nan"), 0.0, 0.0)]
    sys_nan_het.hetatm_coordinates = np.array([[np.nan, 0.0, 0.0]], dtype=np.float32)
    with pytest.raises(OutputFormatError):
        write_pdb_from_system(tmp_path / "nan_het.pdb", sys_nan_het)
    with pytest.raises(OutputFormatError):
        write_cif_from_system(tmp_path / "nan_het.cif", sys_nan_het)

    # BUG-26 & BUG-37 & RE-10: System.from_ca_coords validations & protonation + space/slash
    with pytest.raises(ValueError, match="finite"):
        System.from_ca_coords(np.array([[np.nan, 0.0, 0.0]], dtype=np.float32), "A")
    with pytest.raises(ValueError):
        System.from_ca_coords(np.array([[0.0, 0.0, 0.0]], dtype=np.float32), "A", chain_ids=[-1])
    with pytest.raises(ValueError):
        System.from_ca_coords(np.array([[0.0, 0.0, 0.0]], dtype=np.float32), "A", chain_ids=np.array([-1], dtype=np.int64))
    with pytest.raises(ValueError, match="CRYST1"):
        System.from_ca_coords(np.array([[0.0, 0.0, 0.0]], dtype=np.float32), "A", cryst1="CRYST1 bad")
    sys_sp = System.from_ca_coords(np.zeros((4, 3), dtype=np.float32), "A C / D E")
    assert list(sys_sp.chain_ids) == [0, 0, 1, 1]
    sys_prot = System.from_ca_coords(np.zeros((4, 3), dtype=np.float32), ["HID", "HIE", "CYX", "ASH"])
    assert list(sys_prot.protonation_states) == ["HID", "HIE", "CYX", "ASH"]  # type: ignore[arg-type]

    # BUG-29: Free HETATM MSE ligand stays HETATM while polymer MSE becomes MET
    mse_pdb = tmp_path / "mse.pdb"
    mse_pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "TER\n"
        "HETATM    2  CE  MSE B 501      20.000   0.000   0.000  1.00  0.00           C  \n"
        "END\n"
    )
    sys_mse = system_from_pdb_path(mse_pdb)
    assert len(sys_mse) == 1
    assert sys_mse.hetatm_records is not None and sys_mse.hetatm_records[0].res_name == "MSE"

    # BUG-40: Microheterogeneity res_alt_rank updated on ' ' atom so later altloc A does not wipe CA
    alt_pdb = tmp_path / "alt.pdb"
    alt_pdb.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N  \n"
        "ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      3  CA AALA A   1       1.500   0.100   0.000  0.50  0.00           C  \n"
        "END\n"
    )
    sys_alt = system_from_pdb_path(alt_pdb)
    assert np.allclose(sys_alt.heavy_coordinates[0, 1], [1.45, 0.0, 0.0])

    # BUG-41: Pre-MODEL records flush separately from MODEL 1
    pre_pdb = tmp_path / "pre_model.pdb"
    pre_pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "MODEL        1\n"
        "ATOM      1  CA  GLY A   1       5.000   0.000   0.000  1.00  0.00           C  \n"
        "ENDMDL\n"
    )
    pre_models = systems_from_pdb_path(pre_pdb, all_models=True)
    assert len(pre_models) == 2 and pre_models[0].sequence == "A" and pre_models[1].sequence == "G"

    # BUG-43: Passthrough altloc dedup includes chain_group_id across TER with repeated chain letter
    het_alt_pdb = tmp_path / "het_alt.pdb"
    het_alt_pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "HETATM    2  C1 ALIG A  10      10.000   0.000   0.000  0.50  0.00           C  \n"
        "TER\n"
        "HETATM    3  C1 BLIG A  10      20.000   0.000   0.000  0.50  0.00           C  \n"
        "END\n"
    )
    sys_ha = system_from_pdb_path(het_alt_pdb)
    assert sys_ha.hetatm_records is not None and len(sys_ha.hetatm_records) == 2

    # BUG-45: write_models([]) creates valid minimal files for both PDB and CIF/.gz
    empty_pdb = tmp_path / "empty_m.pdb"
    empty_cif = tmp_path / "empty_m.cif.gz"
    write_pdb_models(empty_pdb, [])
    write_cif_models(empty_cif, [])
    assert empty_pdb.read_text(encoding="utf-8") == "END\n"
    assert gzip.decompress(empty_cif.read_bytes()).decode("utf-8") == "data_cgback\n"

    # BUG-17: Per-frame CRYST1 preserved on multi-MODEL PDB read/write
    c1 = "CRYST1   50.000   50.000   50.000  90.00  90.00  90.00 P 1           1"
    c2 = "CRYST1   60.000   60.000   60.000  90.00  90.00  90.00 P 1           1"
    f1 = System.from_ca_coords(np.array([[0.0, 0.0, 0.0]], dtype=np.float32), "A", cryst1=c1)
    f2 = System.from_ca_coords(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), "A", cryst1=c2)
    m_pdb = tmp_path / "multi_cryst.pdb"
    write_pdb_models(m_pdb, [f1, f2])
    loaded_m = systems_from_pdb_path(m_pdb, all_models=True)
    assert [m.cryst1 for m in loaded_m] == [c1, c2]

    # RE-10: Blank PDB chain ' ' preserved through CIF; _parse_pdb_int rejects 'BAD'; truncated CIF row raises; post-END ignored; empty MODEL 1 tracked; AMBER LYN HZ2/HZ3
    with pytest.raises(ValueError):
        _parse_pdb_int("BAD")
    blank_pdb = tmp_path / "blank_chain.pdb"
    blank_pdb.write_text(
        "ATOM      1  CA  ALA     1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "END\n"
        "ATOM      2  CA  GLY B   2       5.000   0.000   0.000  1.00  0.00           C  \n"
    )
    sys_blank = system_from_pdb_path(blank_pdb)
    assert len(sys_blank) == 1  # post-END ignored
    blank_cif = tmp_path / "blank_chain.cif"
    write_cif_from_system(blank_cif, sys_blank)
    rt_blank = system_from_cif_path(blank_cif)
    assert rt_blank.chain_names is not None and rt_blank.chain_names[0] == " "

    trunc_row_cif = tmp_path / "trunc_row.cif"
    trunc_row_cif.write_text(
        "data_x\nloop_\n_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        "ATOM CA ALA A 0.0 0.0 0.0\nATOM CA GLY\n"
    )
    with pytest.raises(InputFileError):
        system_from_cif_path(trunc_row_cif)

    empty_m1 = tmp_path / "empty_m1.pdb"
    empty_m1.write_text(
        "MODEL        1\nENDMDL\n"
        "MODEL        2\nATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C  \nENDMDL\n"
    )
    em_list = systems_from_pdb_path(empty_m1, all_models=True)
    assert len(em_list) == 2 and len(em_list[0]) == 0 and len(em_list[1]) == 1

    # AMBER LYN (HZ2 + HZ3, no HZ1) -> hydrogen_mask False
    lyn_pdb = tmp_path / "lyn.pdb"
    lyn_pdb.write_text(
        "ATOM      1  N   LYN A   1       0.000   0.000   0.000  1.00  0.00           N  \n"
        "ATOM      2  CA  LYN A   1       1.450   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      3  HA  LYN A   1       1.500   0.500   0.900  1.00  0.00           H  \n"
        "ATOM      4  H1  LYN A   1      -0.400   0.800   0.000  1.00  0.00           H  \n"
        "ATOM      5  H2  LYN A   1      -0.400  -0.800   0.000  1.00  0.00           H  \n"
        "ATOM      6  H3  LYN A   1      -0.400   0.000   0.800  1.00  0.00           H  \n"
        "ATOM      7  HB2 LYN A   1       2.000  -1.000   0.000  1.00  0.00           H  \n"
        "ATOM      8  HB3 LYN A   1       2.000  -1.000   1.000  1.00  0.00           H  \n"
        "ATOM      9  HG2 LYN A   1       3.000  -1.000   0.000  1.00  0.00           H  \n"
        "ATOM     10  HG3 LYN A   1       3.000  -1.000   1.000  1.00  0.00           H  \n"
        "ATOM     11  HD2 LYN A   1       4.000  -1.000   0.000  1.00  0.00           H  \n"
        "ATOM     12  HD3 LYN A   1       4.000  -1.000   1.000  1.00  0.00           H  \n"
        "ATOM     13  HE2 LYN A   1       5.000  -1.000   0.000  1.00  0.00           H  \n"
        "ATOM     14  HE3 LYN A   1       5.000  -1.000   1.000  1.00  0.00           H  \n"
        "ATOM     15  HZ2 LYN A   1       6.000  -1.000   0.000  1.00  0.00           H  \n"
        "ATOM     16  HZ3 LYN A   1       6.000  -1.000   1.000  1.00  0.00           H  \n"
        "END\n"
    )
    sys_lyn = system_from_pdb_path(lyn_pdb)
    assert bool(sys_lyn.hydrogen_mask[0]) is False


def test_iter_cif_tokens_fast_path_edge_cases_and_buffered_writers(tmp_path):
    from cgback.parser import _iter_cif_tokens

    # Exercise fast-path (unquoted lines), leading/trailing whitespace, quotes, inline #, comment lines, and ; blocks
    cif_lines = [
        "data_edge\n",
        "   # full-line comment with leading spaces\n",
        "   _cell.length_a   10.0  # inline comment after unquoted token\n",
        "_struct.title\n",
        ";multiline\n",
        "block;still inside\n",
        ";\n",
        "   _atom_site.label_alt_id   'A B'   \"C'D\"   plain   # trailing comment\n",
        "  ATOM 1 C CA ALA A 1 0.0 0.0 0.0  \n",
        "\t  ATOM\t2\tC\tCA\tGLY\tA\t2\t3.8\t0.0\t0.0\n",
    ]
    tokens = list(_iter_cif_tokens(cif_lines))
    assert tokens == [
        ("data_edge", False),
        ("_cell.length_a", False),
        ("10.0", False),
        ("_struct.title", False),
        ("multiline\nblock;still inside", True),
        ("_atom_site.label_alt_id", False),
        ("A B", True),
        ("C'D", True),
        ("plain", False),
        ("ATOM", False),
        ("1", False),
        ("C", False),
        ("CA", False),
        ("ALA", False),
        ("A", False),
        ("1", False),
        ("0.0", False),
        ("0.0", False),
        ("0.0", False),
        ("ATOM", False),
        ("2", False),
        ("C", False),
        ("CA", False),
        ("GLY", False),
        ("A", False),
        ("2", False),
        ("3.8", False),
        ("0.0", False),
        ("0.0", False),
    ]

    # Buffered chunk writes (> 4096 lines) for both PDB and mmCIF match unbuffered single-line formatting
    n_res = 1100  # 1100 * 4 = 4400 ATOM lines (> 4096 flush threshold)
    ca_coords = np.zeros((n_res, 3), dtype=np.float32)
    ca_coords[:, 0] = np.arange(n_res, dtype=np.float32) * 3.8
    sys_big = System.from_ca_coords(ca_coords, ["GLY"] * n_res)
    for i in range(n_res):
        x0 = i * 3.8
        sys_big.heavy_coordinates[i, 0] = [x0 - 1.4, 0.0, 0.0]
        sys_big.heavy_coordinates[i, 2] = [x0 + 1.4, 0.0, 0.0]
        sys_big.heavy_coordinates[i, 3] = [x0 + 1.4, 1.2, 0.0]
    sys_big.heavy_mask[:] = False

    pdb_out = tmp_path / "chunked.pdb"
    write_pdb_from_system(pdb_out, sys_big)
    pdb_raw = pdb_out.read_bytes()
    assert b"\r\n" not in pdb_raw
    pdb_lines = pdb_raw.decode("utf-8").splitlines()
    atom_pdb = [ln for ln in pdb_lines if ln.startswith("ATOM  ")]
    assert len(atom_pdb) == 4400
    assert pdb_out.read_text(encoding="utf-8") == sys_big.to_pdb_string()
    rt_pdb = system_from_pdb_path(pdb_out, chain_break_cutoff=0.0)
    assert len(rt_pdb) == n_res and np.allclose(rt_pdb.heavy_coordinates[:, :4], sys_big.heavy_coordinates[:, :4], atol=1e-3)

    cif_out = tmp_path / "chunked.cif"
    write_cif_from_system(cif_out, sys_big)
    cif_raw = cif_out.read_bytes()
    assert b"\r\n" not in cif_raw
    cif_lines_out = cif_raw.decode("utf-8").splitlines()
    atom_cif = [ln for ln in cif_lines_out if ln.startswith("ATOM  ")]
    assert len(atom_cif) == 4400
    assert cif_out.read_text(encoding="utf-8") == sys_big.to_cif_string()
    rt_cif = system_from_cif_path(cif_out, chain_break_cutoff=0.0)
    assert len(rt_cif) == n_res and np.allclose(rt_cif.heavy_coordinates[:, :4], sys_big.heavy_coordinates[:, :4], atol=1e-4)
