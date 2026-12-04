import logging
import subprocess
import sys
import tempfile
import types

import numpy as np
import pytest

from cgback.backmapper import CGBackError, EnergyMinimizationError, is_openmm_available
from cgback.backmapper import MinimizationError as PublicMinimizationError
from cgback.minimization import MinimizationError, minimize_energy
from cgback.parser import HEAVY_ATOM_TYPE_ENCODER, HYDROGEN_ATOM_TYPE_ENCODER, RESIDUE_TYPE_ENCODER
from cgback.system import HetatmRecord, System


class _Qty:
    def __init__(self, value):
        self.value = value

    def __mul__(self, other):
        val = other.value if isinstance(other, _Qty) else other
        return _Qty(self.value * val)

    def __rmul__(self, other):
        return _Qty(other * self.value)

    def __truediv__(self, other):
        if isinstance(other, _Qty):
            return self.value / other.value
        return _Qty(self.value / other)

    def __rtruediv__(self, other):
        return other / self.value

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or len(inputs) != 2:
            return NotImplemented
        a, b = inputs
        va = a.value if isinstance(a, _Qty) else a
        vb = b.value if isinstance(b, _Qty) else b
        if ufunc is np.multiply:
            return _Qty(va * vb)
        if ufunc is np.true_divide:
            res = va / vb
            if isinstance(a, _Qty) and isinstance(b, _Qty):
                return res
            return _Qty(res)
        return NotImplemented


def _install_fake_openmm(monkeypatch, *, fail_create_system=False, fail_context=False):
    recorded = {
        "forcefield_args": None,
        "nonbonded_method": None,
        "particle_masses": {},
        "platform_used": None,
        "topology": None,
        "minimize_calls": [],
    }

    openmm_mod = types.ModuleType("openmm")
    app_mod = types.ModuleType("openmm.app")
    omm_mod = types.ModuleType("openmm.openmm")
    unit_mod = types.ModuleType("openmm.unit")

    class FakeOpenMMException(Exception):
        pass

    openmm_mod.OpenMMException = FakeOpenMMException

    class FakeElement:
        def __init__(self, symbol):
            self.symbol = symbol

        @classmethod
        def getBySymbol(cls, symbol):
            return cls(symbol)

    class FakeAtom:
        def __init__(self, index, name, element, residue):
            self.index = index
            self.name = name
            self.element = element
            self.residue = residue

    class FakeResidue:
        def __init__(self, name, chain, id, insertionCode):
            self.name = name
            self.chain = chain
            self.id = id
            self.insertionCode = insertionCode
            self._atoms = []

        def atoms(self):
            return list(self._atoms)

    class FakeChain:
        def __init__(self, id):
            self.id = id

    class FakeTopology:
        def __init__(self):
            self.chains = []
            self.residues = []
            self._atoms = []
            self.bonds = []
            recorded["topology"] = self

        def addChain(self, id=None):
            ch = FakeChain(id)
            self.chains.append(ch)
            return ch

        def addResidue(self, name, chain, id=None, insertionCode=""):
            res = FakeResidue(name, chain, id, insertionCode)
            self.residues.append(res)
            return res

        def addAtom(self, name, element, residue):
            atom = FakeAtom(len(self._atoms), name, element, residue)
            self._atoms.append(atom)
            residue._atoms.append(atom)
            return atom

        def addBond(self, atom1, atom2):
            self.bonds.append((atom1, atom2))

        def atoms(self):
            return list(self._atoms)

    class FakeOpenMMSystem:
        def setParticleMass(self, index, mass):
            recorded["particle_masses"][index] = mass.value if isinstance(mass, _Qty) else mass

    class FakeForceField:
        def __init__(self, *xmls):
            recorded["forcefield_args"] = xmls

        def createSystem(self, topology, nonbondedMethod=None, nonbondedCutoff=None, constraints=None):
            if fail_create_system:
                raise FakeOpenMMException("bad forcefield topology")
            recorded["nonbonded_method"] = nonbondedMethod
            return FakeOpenMMSystem()

    CutoffNonPeriodic = object()

    app_mod.CutoffNonPeriodic = CutoffNonPeriodic
    app_mod.Element = FakeElement
    app_mod.ForceField = FakeForceField
    app_mod.Topology = FakeTopology

    class FakePlatform:
        _platforms = ["CPU", "Reference"]

        def __init__(self, name):
            self._name = name

        def getName(self):
            return self._name

        @classmethod
        def getNumPlatforms(cls):
            return len(cls._platforms)

        @classmethod
        def getPlatform(cls, idx):
            return cls(cls._platforms[idx])

        @classmethod
        def getPlatformByName(cls, name):
            recorded["platform_used"] = name
            return cls(name)

    class FakeState:
        def __init__(self, positions_nm):
            self._positions_nm = positions_nm

        def getPositions(self, asNumpy=False):
            return self._positions_nm * unit_mod.nanometers

    class FakeContext:
        def __init__(self, omm_sys, integrator, platform):
            if fail_context:
                raise FakeOpenMMException("context failure")
            self._positions_nm = None

        def setPositions(self, qty):
            self._positions_nm = np.array(qty.value, dtype=np.float64, copy=True)

        def getState(self, getPositions=False):
            return FakeState(self._positions_nm)

    class FakeMinimizationReporter:
        pass

    class FakeLocalEnergyMinimizer:
        @staticmethod
        def minimize(context, tol, iterations, reporter=None):
            recorded["minimize_calls"].append((iterations, reporter is not None))
            if reporter is not None:
                reporter.report(
                    50,
                    context._positions_nm,
                    np.ones_like(context._positions_nm),
                    {"system energy": -42.5},
                )
            # Shift coordinates by +0.05 nm (= +0.5 A)
            context._positions_nm = context._positions_nm + 0.05

    class FakeVerletIntegrator:
        def __init__(self, step):
            self.step = step

    omm_mod.Context = FakeContext
    omm_mod.LocalEnergyMinimizer = FakeLocalEnergyMinimizer
    omm_mod.MinimizationReporter = FakeMinimizationReporter
    omm_mod.Platform = FakePlatform
    omm_mod.VerletIntegrator = FakeVerletIntegrator

    unit_mod.angstroms = _Qty(0.1)
    unit_mod.nanometers = _Qty(1.0)
    unit_mod.dalton = _Qty(1.0)
    unit_mod.femtoseconds = _Qty(1.0)
    unit_mod.kilojoules_per_mole = _Qty(1.0)

    openmm_mod.app = app_mod
    openmm_mod.openmm = omm_mod
    openmm_mod.unit = unit_mod

    monkeypatch.setitem(sys.modules, "openmm", openmm_mod)
    monkeypatch.setitem(sys.modules, "openmm.app", app_mod)
    monkeypatch.setitem(sys.modules, "openmm.openmm", omm_mod)
    monkeypatch.setitem(sys.modules, "openmm.unit", unit_mod)
    return recorded


def _two_cys_system() -> System:
    heavy = np.full((2, 15, 3), np.nan, dtype=np.float32)
    hydro = np.full((2, 16, 3), np.nan, dtype=np.float32)
    cys = HEAVY_ATOM_TYPE_ENCODER["CYS"]
    cys_h = HYDROGEN_ATOM_TYPE_ENCODER["CYS"]

    for i, x_off in enumerate((0.0, 3.8)):
        heavy[i, cys["N"]] = [x_off - 1.2, 0.0, 0.0]
        heavy[i, cys["CA"]] = [x_off, 0.0, 0.0]
        heavy[i, cys["C"]] = [x_off + 1.2, 0.0, 0.0]
        heavy[i, cys["O"]] = [x_off + 1.5, 1.1, 0.0]
        heavy[i, cys["CB"]] = [x_off, -1.5, 0.0]
        heavy[i, cys["SG"]] = [1.0 if i == 0 else 3.03, -2.5, 0.0]  # 2.03 A disulfide
        hydro[i, cys_h["HA"]] = [x_off, 0.6, 0.8]

    return System(
        chain_ids=np.array([0, 0], dtype=np.uint32),
        residue_types=np.full(2, RESIDUE_TYPE_ENCODER["CYS"], dtype=np.uint8),
        loc_types=np.array([0b01, 0b10], dtype=np.uint8),
        heavy_coordinates=heavy,
        hydrogen_coordinates=hydro,
        heavy_mask=np.array([False, True], dtype=bool),
        hydrogen_mask=np.array([True, True], dtype=bool),
        chain_names=np.array(["P", "P"], dtype=object),
        residue_numbers=np.array([10, 11], dtype=np.int32),
        insertion_codes=np.array(["A", " "], dtype=object),
    )


def test_lazy_non_import_and_availability():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, cgback, cgback.backmapper, cgback.minimization; "
                "assert 'openmm' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_is_openmm_available_reflects_sys_modules(monkeypatch):
    monkeypatch.setitem(sys.modules, "openmm", None)
    assert is_openmm_available() is False
    monkeypatch.setitem(sys.modules, "openmm", types.ModuleType("openmm"))
    assert is_openmm_available() is True


def test_minimization_error_hierarchy_and_missing_openmm(monkeypatch):
    assert issubclass(EnergyMinimizationError, CGBackError)
    assert issubclass(EnergyMinimizationError, MinimizationError)
    assert PublicMinimizationError is EnergyMinimizationError

    empty_sys = System(
        chain_ids=np.empty(0, dtype=np.uint32),
        residue_types=np.empty(0, dtype=np.uint8),
        loc_types=np.empty(0, dtype=np.uint8),
        heavy_coordinates=np.empty((0, 15, 3), dtype=np.float32),
        hydrogen_coordinates=np.empty((0, 16, 3), dtype=np.float32),
        heavy_mask=np.empty(0, dtype=bool),
        hydrogen_mask=np.empty(0, dtype=bool),
    )
    with pytest.raises(MinimizationError, match="empty system"):
        minimize_energy(empty_sys)

    monkeypatch.setitem(sys.modules, "openmm", None)
    with pytest.raises(MinimizationError, match="OpenMM is required"):
        minimize_energy(_two_cys_system())


def test_in_memory_topology_disulfide_pinning_no_tempfiles_and_logger_none(monkeypatch, tmp_path):
    recorded = _install_fake_openmm(monkeypatch)

    def forbid_tempfiles(*args, **kwargs):
        raise AssertionError("minimize_energy must build Topology in memory without temp files")

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", forbid_tempfiles)
    monkeypatch.setattr(tempfile, "TemporaryDirectory", forbid_tempfiles)

    system = _two_cys_system()
    orig_ca = system.heavy_coordinates[0, 1].copy()
    orig_ha = system.hydrogen_coordinates[0, 4].copy()

    # logger=None must succeed cleanly including reporter.report at iteration=50
    minimize_energy(system, cutoff=15.0, iterations=100, log_interval=50, device="auto", logger=None)

    assert list(tmp_path.iterdir()) == []
    assert recorded["forcefield_args"] == ("amber99sbildn.xml", "amber99_obc.xml")

    topo = recorded["topology"]
    assert len(topo.chains) == 1
    assert topo.chains[0].id == "P"
    assert [(r.name, r.id, r.insertionCode) for r in topo.residues] == [("CYS", "10", "A"), ("CYS", "11", "")]

    # Check peptide C[0]-N[1] bond and disulfide SG[0]-SG[1] bond exist in topology
    bond_pairs = {(a.residue.id, a.name, b.residue.id, b.name) for a, b in topo.bonds}
    assert ("10", "C", "11", "N") in bond_pairs
    assert ("10", "SG", "11", "SG") in bond_pairs

    # ignore_existing=False pins both CA atoms and all heavy atoms of res 0 (heavy_mask[0]==False)
    pinned_names = {(a.residue.id, a.name) for a in topo.atoms() if a.index in recorded["particle_masses"]}
    assert ("10", "CA") in pinned_names
    assert ("11", "CA") in pinned_names
    assert ("10", "SG") in pinned_names
    assert ("10", "HA") not in pinned_names  # hydrogen_mask[0]==True -> H free
    assert ("11", "SG") not in pinned_names  # heavy_mask[1]==True -> sidechain free

    # Verify coordinates updated (+0.5 A shift from FakeLocalEnergyMinimizer)
    assert np.allclose(system.heavy_coordinates[0, 1], orig_ca + 0.5, atol=1e-5)
    assert np.allclose(system.hydrogen_coordinates[0, 4], orig_ha + 0.5, atol=1e-5)


def test_ignore_existing_true_and_error_paths(monkeypatch):
    recorded = _install_fake_openmm(monkeypatch)
    system = _two_cys_system()
    logger = logging.getLogger("cgback.test.min")
    minimize_energy(system, ignore_existing=True, device="cpu", logger=logger)
    assert recorded["particle_masses"] == {}
    assert recorded["platform_used"] == "CPU"

    with pytest.raises(MinimizationError, match="Unsupported minimization device"):
        minimize_energy(_two_cys_system(), device="tpu")

    no_coords = _two_cys_system()
    no_coords.heavy_coordinates.fill(np.nan)
    no_coords.hydrogen_coordinates.fill(np.nan)
    with pytest.raises(MinimizationError, match="no finite atomic coordinates"):
        minimize_energy(no_coords)

    _install_fake_openmm(monkeypatch, fail_create_system=True)
    with pytest.raises(MinimizationError, match="Failed to create OpenMM system"):
        minimize_energy(_two_cys_system())

    _install_fake_openmm(monkeypatch, fail_context=True)
    with pytest.raises(MinimizationError, match="Failed to initialize OpenMM context"):
        minimize_energy(_two_cys_system())


def test_interchain_disulfide_cter_oxt_hetatm_exclusion_and_gpu_fallback(monkeypatch):
    recorded = _install_fake_openmm(monkeypatch)
    cys = HEAVY_ATOM_TYPE_ENCODER["CYS"]
    cys_h = HYDROGEN_ATOM_TYPE_ENCODER["CYS"]

    heavy = np.full((2, 15, 3), np.nan, dtype=np.float32)
    hydro = np.full((2, 16, 3), np.nan, dtype=np.float32)
    for i, x_off in enumerate((0.0, 10.0)):
        heavy[i, cys["N"]] = [x_off - 1.2, 0.0, 0.0]
        heavy[i, cys["CA"]] = [x_off, 0.0, 0.0]
        heavy[i, cys["C"]] = [x_off + 1.2, 0.0, 0.0]
        heavy[i, cys["O"]] = [x_off + 1.5, 1.1, 0.0]
        heavy[i, cys["OXT"]] = [x_off + 1.8, -1.1, 0.0]
        heavy[i, cys["CB"]] = [x_off + (2.0 if i == 0 else -2.0), -1.5, 0.0]
        heavy[i, cys["SG"]] = [4.0 if i == 0 else 6.03, -2.0, 0.0]  # 2.03 A inter-chain disulfide
        hydro[i, cys_h["HA"]] = [x_off, 0.6, 0.8]

    system = System(
        chain_ids=np.array([0, 1], dtype=np.uint32),
        residue_types=np.full(2, RESIDUE_TYPE_ENCODER["CYS"], dtype=np.uint8),
        loc_types=np.array([0b11, 0b11], dtype=np.uint8),  # both NTER | CTER
        heavy_coordinates=heavy,
        hydrogen_coordinates=hydro,
        heavy_mask=np.array([False, False], dtype=bool),
        hydrogen_mask=np.array([False, False], dtype=bool),
        chain_names=np.array(["A", "B"], dtype=object),
        residue_numbers=np.array([1, 1], dtype=np.int32),
        hetatm_records=[
            HetatmRecord(
                atom_name="O",
                alt_loc=" ",
                res_name="HOH",
                chain_name="A",
                res_num=501,
                ins_code=" ",
                x=20.0,
                y=20.0,
                z=20.0,
            )
        ],
        hetatm_coordinates=np.array([[20.0, 20.0, 20.0]], dtype=np.float32),
    )

    minimize_energy(system.clone(), device="opencl", logger=None)
    assert recorded["platform_used"] == "CPU"

    recorded = _install_fake_openmm(monkeypatch)
    minimize_energy(system.clone(), device="cuda", logger=None)
    assert recorded["platform_used"] == "CPU"

    topo = recorded["topology"]
    assert [ch.id for ch in topo.chains] == ["A", "B"]
    assert all(r.name == "CYS" for r in topo.residues)  # HETATM HOH excluded

    undirected_bonds = {
        frozenset({(a.residue.chain.id, a.residue.id, a.name), (b.residue.chain.id, b.residue.id, b.name)})
        for a, b in topo.bonds
    }
    # Inter-chain SG-SG disulfide bond present; cross-chain C-N peptide bond absent
    assert frozenset({("A", "1", "SG"), ("B", "1", "SG")}) in undirected_bonds
    assert frozenset({("A", "1", "C"), ("B", "1", "N")}) not in undirected_bonds
    # CTER C-OXT bond present on both chains
    assert frozenset({("A", "1", "C"), ("A", "1", "OXT")}) in undirected_bonds
    assert frozenset({("B", "1", "C"), ("B", "1", "OXT")}) in undirected_bonds
