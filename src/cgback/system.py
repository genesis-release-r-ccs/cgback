"""Core System and HetatmRecord data structures for CGBack."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from cgback.refinement import QualityReport

_CA_SLOT = 1

_PER_RESIDUE_ARRAY_FIELDS: tuple[str, ...] = (
    "chain_ids",
    "residue_types",
    "loc_types",
    "heavy_coordinates",
    "hydrogen_coordinates",
    "heavy_mask",
    "hydrogen_mask",
    "chain_names",
    "residue_numbers",
    "insertion_codes",
    "ter_after_residue",
    "protonation_states",
    "heavy_b_factors",
    "hydrogen_b_factors",
    "heavy_occupancies",
    "is_chain_break_after",
)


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
    record_type: str = "HETATM"
    before_residue_idx: int | None = None
    ter_before: bool = False
    ter_after: bool = False


@dataclasses.dataclass
class System:
    chain_ids: NDArray[np.uint32]
    residue_types: NDArray[np.uint8]
    loc_types: NDArray[np.uint8]
    heavy_coordinates: NDArray[np.float32]
    hydrogen_coordinates: NDArray[np.float32]
    heavy_mask: NDArray[np.bool_]
    hydrogen_mask: NDArray[np.bool_]
    chain_names: NDArray[np.object_] | None = None
    residue_numbers: NDArray[np.int32] | None = None
    insertion_codes: NDArray[np.object_] | None = None
    ter_after_residue: NDArray[np.bool_] | None = None
    cryst1: str | None = None
    box_vectors: NDArray[np.float64] | None = None
    hetatm_records: list[HetatmRecord] | None = None
    hetatm_coordinates: NDArray[np.float32] | None = None
    protonation_states: NDArray[np.object_] | None = None
    heavy_b_factors: NDArray[np.float32] | None = None
    hydrogen_b_factors: NDArray[np.float32] | None = None
    heavy_occupancies: NDArray[np.float32] | None = None
    is_chain_break_after: NDArray[np.bool_] | None = None

    def __post_init__(self) -> None:
        n = len(self.residue_types)
        expected_shapes: tuple[tuple[str, tuple[int, ...], bool], ...] = (
            ("chain_ids", (n,), True),
            ("loc_types", (n,), True),
            ("heavy_coordinates", (n, 15, 3), True),
            ("hydrogen_coordinates", (n, 16, 3), True),
            ("heavy_mask", (n,), True),
            ("hydrogen_mask", (n,), True),
            ("chain_names", (n,), False),
            ("residue_numbers", (n,), False),
            ("insertion_codes", (n,), False),
            ("ter_after_residue", (n,), False),
            ("protonation_states", (n,), False),
            ("is_chain_break_after", (n,), False),
            ("heavy_b_factors", (n, 15), False),
            ("hydrogen_b_factors", (n, 16), False),
            ("heavy_occupancies", (n, 15), False),
            ("box_vectors", (3, 3), False),
        )
        for field_name, expected, required in expected_shapes:
            arr = getattr(self, field_name)
            if (required or arr is not None) and arr.shape != expected:
                raise ValueError(f"{field_name} must have shape {expected}, got {arr.shape}.")

    def __len__(self) -> int:
        return len(self.residue_types)

    def __repr__(self) -> str:
        n_res = len(self)
        n_chains = self.num_chains
        n_heavy = self.num_heavy_atoms
        n_h = self.num_hydrogen_atoms
        n_het = len(self.hetatm_records) if self.hetatm_records else 0
        return (
            f"System(residues={n_res}, chains={n_chains}, "
            f"heavy_atoms={n_heavy}, hydrogens={n_h}, hetatms={n_het})"
        )

    @property
    def num_chains(self) -> int:
        if len(self) == 0:
            return 0
        return int(1 + np.count_nonzero(self.chain_ids[1:] != self.chain_ids[:-1]))

    @property
    def num_heavy_atoms(self) -> int:
        if len(self) == 0:
            return 0
        return int(np.count_nonzero(np.isfinite(self.heavy_coordinates).all(axis=-1)))

    @property
    def num_hydrogen_atoms(self) -> int:
        if len(self) == 0:
            return 0
        return int(np.count_nonzero(np.isfinite(self.hydrogen_coordinates).all(axis=-1)))

    @property
    def num_atoms(self) -> int:
        return self.num_heavy_atoms + self.num_hydrogen_atoms

    @property
    def sequence(self) -> str:
        """One-letter amino-acid sequence across all residues (chains separated by '/')."""
        return "/".join(self.sequences)

    @property
    def sequences(self) -> list[str]:
        """List of 1-letter amino-acid sequences, one per chain segment."""
        if len(self) == 0:
            return []
        from cgback.topology import RESIDUE_TYPE_321, RESIDUE_TYPE_DECODER

        chains: list[list[str]] = []
        prev_cid: int | None = None
        for cid, rtype in zip(self.chain_ids, self.residue_types, strict=True):
            cid_i = int(cid)
            if prev_cid is None or cid_i != prev_cid:
                chains.append([])
                prev_cid = cid_i
            chains[-1].append(RESIDUE_TYPE_321[RESIDUE_TYPE_DECODER[int(rtype)]])
        return ["".join(ch) for ch in chains]

    @property
    def ca_coordinates(self) -> NDArray[np.float32]:
        """View of C-alpha coordinates of shape (N, 3)."""
        return self.heavy_coordinates[:, _CA_SLOT, :]

    @classmethod
    def from_ca_coords(
        cls,
        coords: NDArray[np.floating[Any]] | Sequence[Sequence[float]],
        sequence: str | Sequence[str],
        *,
        chain_ids: Sequence[int] | NDArray[np.integer[Any]] | None = None,
        chain_names: Sequence[str] | None = None,
        residue_numbers: Sequence[int] | NDArray[np.integer[Any]] | None = None,
        cryst1: str | None = None,
        box_vectors: NDArray[np.floating[Any]] | None = None,
        b_factors: Sequence[float] | NDArray[np.floating[Any]] | None = None,
    ) -> System:
        """Construct a coarse-grained C-alpha System directly from coordinates and sequence.

        Parameters
        ----------
        coords:
            Array of shape ``(N, 3)`` with C-alpha positions in Angstroms.
        sequence:
            Either a 1-letter sequence string (chains may be separated with ``'/'`` if
            ``chain_ids`` is omitted) or a sequence of 1-letter / 3-letter residue codes.
        """
        from cgback.parser import determine_loc_types
        from cgback.topology import (
            ALTERNATIVE_RESIDUE_NAME,
            NUM_HEAVY_SLOTS,
            NUM_HYDROGEN_SLOTS,
            PROTONATION_ALIAS_MAP,
            RESIDUE_TYPE_123,
            RESIDUE_TYPE_ENCODER,
            parse_cryst1_box,
        )

        ca = np.asarray(coords, dtype=np.float32)
        if ca.ndim != 2 or ca.shape[1] != 3:
            raise ValueError(f"coords must have shape (N, 3), got {ca.shape}.")
        if not np.isfinite(ca).all():
            raise ValueError("coords must contain only finite values (no NaN or Inf).")
        n = ca.shape[0]

        inferred_chains: list[int] | None = None
        if isinstance(sequence, str):
            raw = sequence.strip()
            if "/" in raw:
                res_tokens: list[str] = []
                inferred_chains = []
                for c_idx, seg in enumerate(raw.split("/")):
                    for ch in seg:
                        if not ch.isspace():
                            res_tokens.append(ch.upper())
                            inferred_chains.append(c_idx)
            else:
                res_tokens = [ch.upper() for ch in raw if not ch.isspace()]
        else:
            res_tokens = [str(tok).strip().upper() for tok in sequence]

        if len(res_tokens) != n:
            raise ValueError(
                f"Length mismatch: got {n} CA coordinates but {len(res_tokens)} residues in sequence."
            )

        res_types = np.empty(n, dtype=np.uint8)
        prot_tags: list[str] = []
        has_prot = False
        for idx, tok in enumerate(res_tokens):
            prot = PROTONATION_ALIAS_MAP.get(tok, "")
            if prot:
                has_prot = True
            prot_tags.append(prot)
            res3 = RESIDUE_TYPE_123.get(tok, tok)
            res3 = ALTERNATIVE_RESIDUE_NAME.get(res3, res3)
            encoded = RESIDUE_TYPE_ENCODER.get(res3)
            if encoded is None:
                raise ValueError(f"Unsupported residue code {tok!r} at index {idx}.")
            res_types[idx] = encoded

        cids: NDArray[np.uint32]
        if chain_ids is not None:
            if isinstance(chain_ids, np.ndarray):
                raw_flat = chain_ids.reshape(-1)
                if raw_flat.dtype == np.bool_ or not np.issubdtype(raw_flat.dtype, np.integer):
                    raise ValueError("chain_ids must contain integer values (not bool or float).")
                if len(raw_flat) != n:
                    raise ValueError(f"chain_ids length {len(raw_flat)} does not match N={n}.")
                if len(raw_flat) > 0 and raw_flat.dtype != np.uint32:
                    min_val = int(raw_flat.min())
                    max_val = int(raw_flat.max())
                    if min_val < 0 or max_val > 2**32 - 1:
                        raise ValueError(
                            f"chain_ids must be in [0, {2**32 - 1}], got range [{min_val}, {max_val}]."
                        )
                cids = raw_flat.astype(np.uint32, copy=False)
            else:
                cid_list = list(chain_ids)
                if len(cid_list) != n:
                    raise ValueError(f"chain_ids length {len(cid_list)} does not match N={n}.")
                for cid_val in cid_list:
                    if isinstance(cid_val, bool) or not isinstance(cid_val, (int, np.integer)):
                        raise ValueError(
                            f"chain_ids must contain integer values (not bool or float), got {cid_val!r}."
                        )
                    ival = int(cid_val)
                    if ival < 0 or ival > 2**32 - 1:
                        raise ValueError(f"chain_ids must be in [0, {2**32 - 1}], got {ival}.")
                cids = np.asarray(cid_list, dtype=np.uint32)
        elif inferred_chains is not None:
            cids = np.asarray(inferred_chains, dtype=np.uint32)
        else:
            cids = np.zeros(n, dtype=np.uint32)

        loc_types = determine_loc_types(cids)
        heavy_coords = np.full((n, NUM_HEAVY_SLOTS, 3), np.nan, dtype=np.float32)
        heavy_coords[:, _CA_SLOT, :] = ca
        hydrogen_coords = np.full((n, NUM_HYDROGEN_SLOTS, 3), np.nan, dtype=np.float32)
        heavy_mask = np.ones(n, dtype=bool)
        hydrogen_mask = np.ones(n, dtype=bool)

        cnames_arr: NDArray[np.object_] | None = None
        if chain_names is not None:
            if len(chain_names) != n:
                raise ValueError(f"chain_names length {len(chain_names)} does not match N={n}.")
            cnames_arr = np.empty(n, dtype=object)
            cnames_arr[:] = [str(c) for c in chain_names]

        resnums_arr: NDArray[np.int32] | None = None
        if residue_numbers is not None:
            resnums_arr = np.asarray(residue_numbers, dtype=np.int32).reshape(-1)
            if len(resnums_arr) != n:
                raise ValueError(f"residue_numbers length {len(resnums_arr)} does not match N={n}.")

        heavy_bf: NDArray[np.float32] | None = None
        if b_factors is not None:
            bf = np.asarray(b_factors, dtype=np.float32).reshape(-1)
            if len(bf) != n:
                raise ValueError(f"b_factors length {len(bf)} does not match N={n}.")
            heavy_bf = np.full((n, NUM_HEAVY_SLOTS), np.nan, dtype=np.float32)
            heavy_bf[:, 1] = bf

        if box_vectors is not None:
            resolved_box: NDArray[np.float64] | None = np.asarray(box_vectors, dtype=np.float64)
        elif cryst1 is not None:
            resolved_box = parse_cryst1_box(cryst1)
            if resolved_box is None:
                raise ValueError(f"Malformed or degenerate CRYST1 record: {cryst1!r}")
        else:
            resolved_box = None

        prot_arr: NDArray[np.object_] | None = None
        if has_prot:
            prot_arr = np.empty(n, dtype=object)
            prot_arr[:] = prot_tags

        ter_after = np.zeros(n, dtype=bool)
        if n > 0:
            if n > 1:
                ter_after[:-1] = cids[1:] != cids[:-1]
            ter_after[-1] = True

        return cls(
            chain_ids=cids,
            residue_types=res_types,
            loc_types=loc_types,
            heavy_coordinates=heavy_coords,
            hydrogen_coordinates=hydrogen_coords,
            heavy_mask=heavy_mask,
            hydrogen_mask=hydrogen_mask,
            chain_names=cnames_arr,
            residue_numbers=resnums_arr,
            ter_after_residue=ter_after,
            cryst1=cryst1,
            box_vectors=resolved_box,
            protonation_states=prot_arr,
            heavy_b_factors=heavy_bf,
        )

    def to_pdb_string(self) -> str:
        """Serialize this System to a PDB-format string."""
        from cgback.parser import system_to_pdb_string

        return system_to_pdb_string(self)

    def to_cif_string(self) -> str:
        """Serialize this System to an mmCIF-format string."""
        from cgback.parser import system_to_cif_string

        return system_to_cif_string(self)

    def check_quality(
        self,
        *,
        check_clashes: bool = True,
        check_hetatm: bool = True,
        check_peptide_geometry: bool = True,
    ) -> QualityReport:
        """Inspect clashes, ring penetrations, chirality, peptide geometry, and disulfides."""
        from cgback.refinement import check_quality

        return check_quality(
            self,
            check_clashes=check_clashes,
            check_hetatm=check_hetatm,
            check_peptide_geometry=check_peptide_geometry,
        )

    def clone(self) -> System:
        return _build_derived_system(self)


def _build_derived_system(system: System, idx: NDArray[np.intp] | None = None) -> System:
    kwargs: dict[str, Any] = {
        name: (
            None
            if (val := getattr(system, name)) is None
            else (val.copy() if idx is None else val[idx])
        )
        for name in _PER_RESIDUE_ARRAY_FIELDS
    }
    kwargs["cryst1"] = system.cryst1
    kwargs["box_vectors"] = system.box_vectors.copy() if system.box_vectors is not None else None
    kwargs["hetatm_records"] = (
        [dataclasses.replace(rec) for rec in system.hetatm_records]
        if system.hetatm_records is not None
        else None
    )
    kwargs["hetatm_coordinates"] = (
        system.hetatm_coordinates.copy() if system.hetatm_coordinates is not None else None
    )
    return System(**kwargs)


def subsystem_from_indexes(system: System, indexes: Sequence[int] | NDArray[Any]) -> System:
    return _build_derived_system(system, np.asarray(indexes, dtype=np.intp))


def update_system_from_subsystem(
    system: System, subsystem: System, indexes: Sequence[int] | NDArray[Any]
) -> System:
    idx = np.asarray(indexes, dtype=np.intp)
    for field_name in _PER_RESIDUE_ARRAY_FIELDS:
        dst = getattr(system, field_name)
        src = getattr(subsystem, field_name)
        if dst is not None and src is not None:
            dst[idx] = src
    return system


def apply_ignore_existing(system: System) -> None:
    """Wipe non-CA coordinates and mark all heavy/hydrogen atoms for regeneration."""
    system.heavy_coordinates[:, :_CA_SLOT, :] = np.nan
    system.heavy_coordinates[:, _CA_SLOT + 1 :, :] = np.nan
    system.hydrogen_coordinates.fill(np.nan)
    system.heavy_mask.fill(True)
    system.hydrogen_mask.fill(True)


__all__ = [
    "HetatmRecord",
    "System",
    "apply_ignore_existing",
    "subsystem_from_indexes",
    "update_system_from_subsystem",
]
