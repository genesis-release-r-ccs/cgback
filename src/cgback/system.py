import dataclasses
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


@dataclasses.dataclass
class HetatmRecord:
    atom_name: str
    alt_loc: str
    res_name: str
    chain_name: str
    res_num: int
    ins_code: str
    x: float
    y: float
    z: float
    occupancy: float = 1.0
    b_factor: float = 0.0
    element: str = ""
    charge: str = ""


@dataclasses.dataclass
class System:
    chain_ids: NDArray
    residue_types: NDArray
    loc_types: NDArray
    heavy_coordinates: NDArray
    hydrogen_coordinates: NDArray
    heavy_mask: NDArray
    hydrogen_mask: NDArray
    chain_names: NDArray | None = None
    residue_numbers: NDArray | None = None
    insertion_codes: NDArray | None = None
    ter_after_residue: NDArray | None = None
    cryst1: str | None = None
    hetatm_records: list[HetatmRecord] | None = None
    hetatm_coordinates: NDArray | None = None

    def __len__(self) -> int:
        return len(self.residue_types)

    def clone(self) -> "System":
        return System(
            chain_ids=self.chain_ids.copy(),
            residue_types=self.residue_types.copy(),
            loc_types=self.loc_types.copy(),
            heavy_coordinates=self.heavy_coordinates.copy(),
            hydrogen_coordinates=self.hydrogen_coordinates.copy(),
            heavy_mask=self.heavy_mask.copy(),
            hydrogen_mask=self.hydrogen_mask.copy(),
            chain_names=self.chain_names.copy() if self.chain_names is not None else None,
            residue_numbers=self.residue_numbers.copy() if self.residue_numbers is not None else None,
            insertion_codes=self.insertion_codes.copy() if self.insertion_codes is not None else None,
            ter_after_residue=self.ter_after_residue.copy() if self.ter_after_residue is not None else None,
            cryst1=self.cryst1,
            hetatm_records=(
                [dataclasses.replace(rec) for rec in self.hetatm_records]
                if self.hetatm_records is not None
                else None
            ),
            hetatm_coordinates=(
                self.hetatm_coordinates.copy() if self.hetatm_coordinates is not None else None
            ),
        )


def subsystem_from_indexes(system: System, indexes: Sequence[int] | NDArray) -> System:
    idx = np.asarray(indexes, dtype=np.intp)
    return System(
        chain_ids=system.chain_ids[idx],
        residue_types=system.residue_types[idx],
        loc_types=system.loc_types[idx],
        heavy_coordinates=system.heavy_coordinates[idx],
        hydrogen_coordinates=system.hydrogen_coordinates[idx],
        heavy_mask=system.heavy_mask[idx],
        hydrogen_mask=system.hydrogen_mask[idx],
        chain_names=system.chain_names[idx] if system.chain_names is not None else None,
        residue_numbers=system.residue_numbers[idx] if system.residue_numbers is not None else None,
        insertion_codes=system.insertion_codes[idx] if system.insertion_codes is not None else None,
        ter_after_residue=(
            system.ter_after_residue[idx] if system.ter_after_residue is not None else None
        ),
        cryst1=system.cryst1,
        hetatm_records=(
            [dataclasses.replace(rec) for rec in system.hetatm_records]
            if system.hetatm_records is not None
            else None
        ),
        hetatm_coordinates=(
            system.hetatm_coordinates.copy() if system.hetatm_coordinates is not None else None
        ),
    )


def update_system_from_subsystem(
    system: System, subsystem: System, indexes: Sequence[int] | NDArray
) -> System:
    idx = np.asarray(indexes, dtype=np.intp)
    system.chain_ids[idx] = subsystem.chain_ids
    system.residue_types[idx] = subsystem.residue_types
    system.loc_types[idx] = subsystem.loc_types
    system.heavy_coordinates[idx] = subsystem.heavy_coordinates
    system.hydrogen_coordinates[idx] = subsystem.hydrogen_coordinates
    system.heavy_mask[idx] = subsystem.heavy_mask
    system.hydrogen_mask[idx] = subsystem.hydrogen_mask

    if system.chain_names is not None and subsystem.chain_names is not None:
        system.chain_names[idx] = subsystem.chain_names
    if system.residue_numbers is not None and subsystem.residue_numbers is not None:
        system.residue_numbers[idx] = subsystem.residue_numbers
    if system.insertion_codes is not None and subsystem.insertion_codes is not None:
        system.insertion_codes[idx] = subsystem.insertion_codes
    if system.ter_after_residue is not None and subsystem.ter_after_residue is not None:
        system.ter_after_residue[idx] = subsystem.ter_after_residue

    return system
