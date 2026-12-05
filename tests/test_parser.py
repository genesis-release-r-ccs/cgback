import gzip
import inspect
import logging
from pathlib import Path

import numpy as np

import cgback.parser as parser_mod
from cgback.parser import (
    HEAVY_ATOM_TYPE_ENCODER,
    HYDROGEN_ATOM_TYPE_ENCODER,
    LOC_TYPE_ENCODER,
    RESIDUE_TYPE_ENCODER,
    _format_pdb_atom_name,
    _format_pdb_resnum,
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
    assert atom_lines[99999][6:11] == "    1"
    assert atom_lines[100000][6:11] == "    2"
    expected_het_serial = (len(atom_lines) % 99999) + 1
    assert het_lines[0][6:11] == f"{expected_het_serial:>5}"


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
