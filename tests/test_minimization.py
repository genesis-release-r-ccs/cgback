import logging
import subprocess
import sys
import tempfile
import types

import numpy as np
import pytest

import cgback
from cgback.backmapper import is_openmm_available
from cgback.exceptions import CGBackError, EnergyMinimizationError
from cgback.exceptions import MinimizationError as PublicMinimizationError
from cgback.minimization import MinimizationError, MinimizationResult, minimize_energy
from cgback.system import HetatmRecord, System
from cgback.topology import (
    HEAVY_ATOM_TYPE_ENCODER,
    HYDROGEN_ATOM_TYPE_ENCODER,
    RESIDUE_TYPE_ENCODER,
)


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


def _install_fake_openmm(
    monkeypatch,
    *,
    fail_create_system=False,
    fail_context=False,
    fail_platforms=(),
    platforms=("CPU", "Reference"),
    system_forces=None,
):
    recorded = {
        "forcefield_args": None,
        "nonbonded_method": None,
        "nonbonded_cutoff": None,
        "particle_masses": {},
        "added_particles": [],
        "added_forces": [],
        "box_vectors": None,
        "platform_used": None,
        "platforms_tried": [],
        "topology": None,
        "minimize_calls": [],
    }

    openmm_mod = types.ModuleType("openmm")
    app_mod = types.ModuleType("openmm.app")
    omm_mod = types.ModuleType("openmm.openmm")
    unit_mod = types.ModuleType("openmm.unit")

    class FakeOpenMMException(Exception):
        pass

    class FakeVec3:
        def __init__(self, x, y, z):
            self.x, self.y, self.z = float(x), float(y), float(z)

        def __mul__(self, other):
            return _Qty((self.x, self.y, self.z))

    class FakeCustomExternalForce:
        def __init__(self, expr):
            self.expr = expr
            self.globals = {}
            self.per_particle_params = []
            self.particles = []

        def addGlobalParameter(self, name, val):
            self.globals[name] = val

        def addPerParticleParameter(self, name):
            self.per_particle_params.append(name)

        def addParticle(self, idx, params):
            self.particles.append((idx, list(params)))

    class FakeCustomNonbondedForce:
        NoCutoff = 0
        CutoffNonPeriodic = 1
        CutoffPeriodic = 2

        def __init__(self, expr):
            self.expr = expr
            self.globals = {}
            self.per_particle_params = []
            self.particles = []
            self.exclusions = []
            self.interaction_groups = []
            self.nonbonded_method = None
            self.cutoff_distance = None

        def addGlobalParameter(self, name, val):
            self.globals[name] = val

        def addPerParticleParameter(self, name):
            self.per_particle_params.append(name)

        def addParticle(self, params):
            self.particles.append(list(params))

        def addExclusion(self, p1, p2):
            self.exclusions.append((int(p1), int(p2)))

        def addInteractionGroup(self, g1, g2):
            self.interaction_groups.append((set(g1), set(g2)))

        def setNonbondedMethod(self, method):
            self.nonbonded_method = method

        def setCutoffDistance(self, dist):
            self.cutoff_distance = dist

    openmm_mod.OpenMMException = FakeOpenMMException
    openmm_mod.Vec3 = FakeVec3
    openmm_mod.CustomExternalForce = FakeCustomExternalForce
    openmm_mod.CustomNonbondedForce = FakeCustomNonbondedForce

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
            self.periodic_box_vectors = None
            recorded["topology"] = self

        def setPeriodicBoxVectors(self, vecs):
            self.periodic_box_vectors = vecs
            recorded["box_vectors"] = vecs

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
        def __init__(self, num_particles):
            self._num_particles = num_particles
            self._forces = list(system_forces) if system_forces is not None else []

        def getForces(self):
            return list(self._forces)

        def setParticleMass(self, index, mass):
            recorded["particle_masses"][index] = mass.value if isinstance(mass, _Qty) else mass

        def addParticle(self, mass):
            idx = self._num_particles
            self._num_particles += 1
            m_val = mass.value if isinstance(mass, _Qty) else mass
            recorded["added_particles"].append((idx, m_val))
            return idx

        def addForce(self, force):
            recorded["added_forces"].append(force)

        def setDefaultPeriodicBoxVectors(self, a, b, c):
            recorded["box_vectors"] = (a, b, c)

    class FakeForceField:
        def __init__(self, *xmls):
            recorded["forcefield_args"] = xmls

        def createSystem(self, topology, nonbondedMethod=None, nonbondedCutoff=None, constraints=None):
            if fail_create_system:
                raise FakeOpenMMException("bad forcefield topology")
            recorded["nonbonded_method"] = nonbondedMethod
            recorded["nonbonded_cutoff"] = (
                nonbondedCutoff.value if isinstance(nonbondedCutoff, _Qty) else nonbondedCutoff
            )
            return FakeOpenMMSystem(len(topology.atoms()))

    CutoffNonPeriodic = object()
    CutoffPeriodic = object()

    app_mod.CutoffNonPeriodic = CutoffNonPeriodic
    app_mod.CutoffPeriodic = CutoffPeriodic
    app_mod.Element = FakeElement
    app_mod.ForceField = FakeForceField
    app_mod.Topology = FakeTopology
    recorded["CutoffNonPeriodic"] = CutoffNonPeriodic
    recorded["CutoffPeriodic"] = CutoffPeriodic

    class FakePlatform:
        _platforms = list(platforms)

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
            recorded["platforms_tried"].append(name)
            return cls(name)

    class FakeState:
        def __init__(self, positions_nm, energy_kj):
            self._positions_nm = positions_nm
            self._energy_kj = energy_kj

        def getPositions(self, asNumpy=False):
            return self._positions_nm * unit_mod.nanometers

        def getPotentialEnergy(self):
            return self._energy_kj * unit_mod.kilojoules_per_mole

    class FakeContext:
        def __init__(self, omm_sys, integrator, platform):
            if fail_context or platform.getName() in fail_platforms:
                raise FakeOpenMMException(f"context failure on {platform.getName()}")
            recorded["platform_used"] = platform.getName()
            self._positions_nm = None
            self._energy_kj = 125.0

        def setPositions(self, qty):
            self._positions_nm = np.array(qty.value, dtype=np.float64, copy=True)

        def getState(self, getPositions=False, getEnergy=False):
            return FakeState(self._positions_nm, self._energy_kj)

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
                    np.full_like(context._positions_nm, 2.0),
                    {"system energy": -42.5},
                )
            context._positions_nm = context._positions_nm + 0.05
            context._energy_kj = -42.5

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


def test_minimization_error_unified_identity_and_missing_openmm(monkeypatch):
    assert issubclass(EnergyMinimizationError, CGBackError)
    assert cgback.MinimizationError is MinimizationError
    assert PublicMinimizationError is EnergyMinimizationError
    assert EnergyMinimizationError is MinimizationError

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


def test_in_memory_topology_defaults_amber14_gbn2_and_energy_reporting(monkeypatch, tmp_path):
    recorded = _install_fake_openmm(monkeypatch)

    def forbid_tempfiles(*args, **kwargs):
        raise AssertionError("minimize_energy must build Topology in memory without temp files")

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", forbid_tempfiles)
    monkeypatch.setattr(tempfile, "TemporaryDirectory", forbid_tempfiles)

    system = _two_cys_system()
    orig_ca = system.heavy_coordinates[0, 1].copy()
    orig_ha = system.hydrogen_coordinates[0, 4].copy()

    result = minimize_energy(system, cutoff=15.0, iterations=100, log_interval=50, device="auto", logger=None)
    assert isinstance(result, MinimizationResult)
    assert result.initial_energy_kj == pytest.approx(125.0)
    assert result.final_energy_kj == pytest.approx(-42.5)
    assert result.platform == "CPU"

    assert list(tmp_path.iterdir()) == []
    # v1.3.0 default force field is amber14 + gbn2
    assert recorded["forcefield_args"] == ("amber14/protein.ff14SB.xml", "implicit/gbn2.xml")

    topo = recorded["topology"]
    assert len(topo.chains) == 1
    assert topo.chains[0].id == "P"
    assert [(r.name, r.id, r.insertionCode) for r in topo.residues] == [("CYS", "10", "A"), ("CYS", "11", "")]

    # Check peptide C[0]-N[1] bond and disulfide SG[0]-SG[1] bond exist in topology
    bond_pairs = {(a.residue.id, a.name, b.residue.id, b.name) for a, b in topo.bonds}
    assert ("10", "C", "11", "N") in bond_pairs
    assert ("10", "SG", "11", "SG") in bond_pairs

    # Default ignore_existing=False + ca_restraint="frozen" pins both CAs and res 0 heavy atoms
    pinned_names = {(a.residue.id, a.name) for a in topo.atoms() if a.index in recorded["particle_masses"]}
    assert ("10", "CA") in pinned_names
    assert ("11", "CA") in pinned_names
    assert ("10", "SG") in pinned_names
    assert ("10", "HA") not in pinned_names  # hydrogen_mask[0]==True -> H free
    assert ("11", "SG") not in pinned_names  # heavy_mask[1]==True -> sidechain free

    assert np.allclose(system.heavy_coordinates[0, 1], orig_ca + 0.5, atol=1e-5)
    assert np.allclose(system.hydrogen_coordinates[0, 4], orig_ha + 0.5, atol=1e-5)


def test_option_b_pinning_ca_restraints_and_forcefield_presets(monkeypatch):
    # Option B: ignore_existing=True with default ca_restraint="frozen" STILL freezes CAs
    recorded = _install_fake_openmm(monkeypatch)
    minimize_energy(_two_cys_system(), ignore_existing=True, ca_restraint="frozen", device="cpu")
    topo = recorded["topology"]
    pinned = {(a.residue.id, a.name) for a in topo.atoms() if a.index in recorded["particle_masses"]}
    assert pinned == {("10", "CA"), ("11", "CA")}

    # ignore_existing=True + ca_restraint="free" leaves ALL atoms unpinned
    recorded = _install_fake_openmm(monkeypatch)
    minimize_energy(
        _two_cys_system(),
        ignore_existing=True,
        ca_restraint="free",
        force_field="amber99sbildn",
        solvent="obc",
        device="cpu",
    )
    assert recorded["particle_masses"] == {}
    assert recorded["forcefield_args"] == ("amber99sbildn.xml", "amber99_obc.xml")

    # Harmonic CA restraint (K=500.0) adds CustomExternalForce instead of mass=0 on CAs
    recorded = _install_fake_openmm(monkeypatch)
    minimize_energy(
        _two_cys_system(),
        ignore_existing=True,
        ca_restraint=500.0,
        solvent="vacuum",
        device="cpu",
    )
    assert recorded["particle_masses"] == {}
    assert recorded["forcefield_args"] == ("amber14/protein.ff14SB.xml",)
    ext_forces = [f for f in recorded["added_forces"] if hasattr(f, "globals") and "k_ca" in f.globals]
    assert len(ext_forces) == 1
    assert ext_forces[0].globals["k_ca"] == pytest.approx(500.0)
    assert len(ext_forces[0].particles) == 2

    # Error paths
    with pytest.raises(MinimizationError, match="Unsupported minimization device"):
        minimize_energy(_two_cys_system(), device="tpu")

    no_coords = _two_cys_system()
    no_coords.heavy_coordinates.fill(np.nan)
    no_coords.hydrogen_coordinates.fill(np.nan)
    with pytest.raises(MinimizationError, match="no parameterizable residues"):
        minimize_energy(no_coords)

    _install_fake_openmm(monkeypatch, fail_create_system=True)
    with pytest.raises(MinimizationError, match="Failed to create OpenMM system"):
        minimize_energy(_two_cys_system())

    _install_fake_openmm(monkeypatch, fail_context=True)
    with pytest.raises(MinimizationError, match="Failed to initialize OpenMM context"):
        minimize_energy(_two_cys_system())


def test_hetatm_obstacles_pbc_clamping_single_res_skip_and_auto_fallback(monkeypatch, caplog):
    # 1. HETATM frozen steric obstacle force + PBC cutoff auto-clamping + auto CUDA->CPU fallback
    recorded = _install_fake_openmm(
        monkeypatch, platforms=("CUDA", "CPU"), fail_platforms=("CUDA",)
    )
    sys_box = _two_cys_system()
    sys_box.cryst1 = "CRYST1   20.000   20.000   20.000  90.00  90.00  90.00 P 1           1"
    sys_box.hetatm_records = [
        HetatmRecord("ZN", " ", "ZN", "A", 501, " ", 5.0, 0.0, 0.0, element="ZN")
    ]
    sys_box.hetatm_coordinates = np.array([[5.0, 0.0, 0.0]], dtype=np.float32)

    logger = logging.getLogger("cgback.test.min.pbc")
    with caplog.at_level(logging.WARNING, logger="cgback.test.min.pbc"):
        res = minimize_energy(
            sys_box,
            cutoff=15.0,  # exceeds 0.49 * 20 = 9.8 A -> auto-clamped
            pbc=True,
            hetatm_obstacles=True,
            device="auto",
            logger=logger,
        )
    assert res.platform == "CPU"
    assert recorded["platforms_tried"] == ["CUDA", "CPU"]
    assert recorded["nonbonded_method"] is recorded["CutoffPeriodic"]
    assert recorded["nonbonded_cutoff"] == pytest.approx(0.98, abs=1e-4)  # 9.8 A = 0.98 nm
    assert "clamping cutoff" in caplog.text
    # Frozen obstacle particle (mass 0) + CustomNonbondedForce added
    assert len(recorded["added_particles"]) == 1
    assert recorded["added_particles"][0][1] == 0.0
    nb_forces = [f for f in recorded["added_forces"] if hasattr(f, "interaction_groups")]
    assert len(nb_forces) == 1
    assert len(nb_forces[0].interaction_groups) == 1

    # 2. Single-residue isolated fragments (NTER | CTER) are safely excluded with warning
    caplog.clear()
    recorded = _install_fake_openmm(monkeypatch)
    sys_mix = _two_cys_system()
    # Append an isolated single-residue ALA chain
    heavy3 = np.concatenate([sys_mix.heavy_coordinates, np.full((1, 15, 3), np.nan, dtype=np.float32)], axis=0)
    heavy3[2, :4] = [[20.0, 0.0, 0.0], [21.0, 0.0, 0.0], [22.0, 0.0, 0.0], [22.5, 1.0, 0.0]]
    hydro3 = np.concatenate([sys_mix.hydrogen_coordinates, np.full((1, 16, 3), np.nan, dtype=np.float32)], axis=0)
    sys_iso = System(
        chain_ids=np.array([0, 0, 1], dtype=np.uint32),
        residue_types=np.array(
            [RESIDUE_TYPE_ENCODER["CYS"], RESIDUE_TYPE_ENCODER["CYS"], RESIDUE_TYPE_ENCODER["ALA"]],
            dtype=np.uint8,
        ),
        loc_types=np.array([0b01, 0b10, 0b11], dtype=np.uint8),
        heavy_coordinates=heavy3,
        hydrogen_coordinates=hydro3,
        heavy_mask=np.array([False, True, True], dtype=bool),
        hydrogen_mask=np.array([True, True, True], dtype=bool),
    )
    orig_iso_ca = sys_iso.heavy_coordinates[2, 1].copy()
    with caplog.at_level(logging.WARNING, logger="cgback.test.min.pbc"):
        res_iso = minimize_energy(sys_iso, device="cpu", logger=logger)
    assert res_iso.skipped_single_residues == 1
    assert len(recorded["topology"].residues) == 2
    assert np.array_equal(sys_iso.heavy_coordinates[2, 1], orig_iso_ca)
    assert "single-residue" in caplog.text.lower()


def test_interchain_disulfide_and_cter_oxt_bonds(monkeypatch):
    recorded = _install_fake_openmm(monkeypatch)
    cys = HEAVY_ATOM_TYPE_ENCODER["CYS"]
    cys_h = HYDROGEN_ATOM_TYPE_ENCODER["CYS"]

    # Two 2-residue chains (A: res 0-1, B: res 2-3) with an inter-chain disulfide between res 1 and res 2
    heavy = np.full((4, 15, 3), np.nan, dtype=np.float32)
    hydro = np.full((4, 16, 3), np.nan, dtype=np.float32)
    xs = [0.0, 3.8, 12.0, 15.8]
    for i, x_off in enumerate(xs):
        heavy[i, cys["N"]] = [x_off - 1.2, 0.0, 0.0]
        heavy[i, cys["CA"]] = [x_off, 0.0, 0.0]
        heavy[i, cys["C"]] = [x_off + 1.2, 0.0, 0.0]
        heavy[i, cys["O"]] = [x_off + 1.5, 1.1, 0.0]
        if i in (1, 3):
            heavy[i, cys["OXT"]] = [x_off + 1.8, -1.1, 0.0]
        heavy[i, cys["CB"]] = [x_off, -1.5, 0.0]
        heavy[i, cys["SG"]] = [x_off, -3.0, 0.0]
        hydro[i, cys_h["HA"]] = [x_off, 0.6, 0.8]
    # Place SG[1] and SG[2] 2.03 A apart
    heavy[1, cys["SG"]] = [7.0, -2.0, 0.0]
    heavy[2, cys["SG"]] = [9.03, -2.0, 0.0]

    system = System(
        chain_ids=np.array([0, 0, 1, 1], dtype=np.uint32),
        residue_types=np.full(4, RESIDUE_TYPE_ENCODER["CYS"], dtype=np.uint8),
        loc_types=np.array([0b01, 0b10, 0b01, 0b10], dtype=np.uint8),
        heavy_coordinates=heavy,
        hydrogen_coordinates=hydro,
        heavy_mask=np.zeros(4, dtype=bool),
        hydrogen_mask=np.zeros(4, dtype=bool),
        chain_names=np.array(["A", "A", "B", "B"], dtype=object),
        residue_numbers=np.array([1, 2, 1, 2], dtype=np.int32),
    )

    minimize_energy(system, device="cpu", logger=None)
    topo = recorded["topology"]
    assert [ch.id for ch in topo.chains] == ["A", "B"]
    undirected_bonds = {
        frozenset({(a.residue.chain.id, a.residue.id, a.name), (b.residue.chain.id, b.residue.id, b.name)})
        for a, b in topo.bonds
    }
    assert frozenset({("A", "2", "SG"), ("B", "1", "SG")}) in undirected_bonds
    assert frozenset({("A", "2", "C"), ("B", "1", "N")}) not in undirected_bonds
    assert frozenset({("A", "2", "C"), ("A", "2", "OXT")}) in undirected_bonds
    assert frozenset({("B", "2", "C"), ("B", "2", "OXT")}) in undirected_bonds


def test_c02_custom_gb_force_hetatm_obstacle_non_zero_or(monkeypatch):
    class CustomGBForce:
        def __init__(self, param_names):
            self._names = list(param_names)
            self.added_particles = []

        def getNumPerParticleParameters(self):
            return len(self._names)

        def getPerParticleParameterName(self, idx):
            return self._names[idx]

        def addParticle(self, params):
            self.added_particles.append(list(params))

    class NonbondedForce:
        def __init__(self, exceptions):
            self._exceptions = list(exceptions)
            self.added_particles = []

        def getNumExceptions(self):
            return len(self._exceptions)

        def getExceptionParameters(self, idx):
            p1, p2 = self._exceptions[idx]
            return (p1, p2, 0.0, 0.1, 0.0)

        def addParticle(self, q, sigma, eps):
            self.added_particles.append((q, sigma, eps))

    nb_force = NonbondedForce([(0, 1), (1, 2), (0, 2)])
    gb_gbn2 = CustomGBForce(["charge", "or", "sr", "alpha", "beta", "gamma"])
    recorded = _install_fake_openmm(monkeypatch, system_forces=[nb_force, gb_gbn2])

    sys_het = _two_cys_system()
    sys_het.hetatm_records = [
        HetatmRecord("ZN", " ", "ZN", "A", 501, " ", 15.0, 0.0, 0.0, element="ZN")
    ]
    sys_het.hetatm_coordinates = np.array([[15.0, 0.0, 0.0]], dtype=np.float32)

    minimize_energy(sys_het, hetatm_obstacles=True, device="cpu")
    assert len(gb_gbn2.added_particles) == 1
    params = gb_gbn2.added_particles[0]
    assert params[0] == pytest.approx(0.0)
    assert params[1] == pytest.approx(0.15)
    assert params[2:] == [0.0, 0.0, 0.0, 0.0]
    # CustomNonbondedForce obstacle force must mirror all NonbondedForce exceptions as exclusions
    obs_forces = [f for f in recorded["added_forces"] if hasattr(f, "exclusions")]
    assert len(obs_forces) == 1
    assert obs_forces[0].exclusions == [(0, 1), (1, 2), (0, 2)]

    # CustomGBForce using "radius" parameter naming also gets non-zero radius
    gb_radius = CustomGBForce(["q", "radius", "scale"])
    _install_fake_openmm(monkeypatch, system_forces=[gb_radius])
    minimize_energy(sys_het, hetatm_obstacles=True, device="cpu")
    assert gb_radius.added_particles == [[0.0, 0.15, 0.0]]

    # Fallback when getPerParticleParameterName is absent sets index 1 ("or") to 0.15
    class LegacyCustomGBForce:
        def __init__(self):
            self.added_particles = []

        def getNumPerParticleParameters(self):
            return 3

        def addParticle(self, params):
            self.added_particles.append(list(params))

    CustomGBForce_legacy = type("CustomGBForce", (LegacyCustomGBForce,), {})
    gb_legacy = CustomGBForce_legacy()
    _install_fake_openmm(monkeypatch, system_forces=[gb_legacy])
    minimize_energy(sys_het, hetatm_obstacles=True, device="cpu")
    assert gb_legacy.added_particles == [[0.0, 0.15, 0.0]]


def test_c06_small_pbc_box_clamps_hetatm_obstacle_cutoff(monkeypatch):
    recorded = _install_fake_openmm(monkeypatch)
    sys_small = _two_cys_system()
    sys_small.cryst1 = "CRYST1    8.000    8.000    8.000  90.00  90.00  90.00 P 1           1"
    sys_small.hetatm_records = [
        HetatmRecord("ZN", " ", "ZN", "A", 501, " ", 4.0, 0.0, 0.0, element="ZN")
    ]
    sys_small.hetatm_coordinates = np.array([[4.0, 0.0, 0.0]], dtype=np.float32)

    minimize_energy(sys_small, cutoff=15.0, pbc=True, hetatm_obstacles=True, device="cpu")
    effective_cutoff_nm = recorded["nonbonded_cutoff"]
    assert effective_cutoff_nm == pytest.approx(0.392, abs=1e-4)
    nb_forces = [f for f in recorded["added_forces"] if hasattr(f, "cutoff_distance")]
    assert len(nb_forces) == 1
    assert nb_forces[0].cutoff_distance <= effective_cutoff_nm + 1e-9
    assert nb_forces[0].cutoff_distance == pytest.approx(0.392, abs=1e-4)


def test_c08_ignore_existing_false_pins_unmasked_ca_and_excludes_restraint(monkeypatch, caplog):
    # _two_cys_system has heavy_mask = [False, True]
    recorded = _install_fake_openmm(monkeypatch)
    logger = logging.getLogger("cgback.test.c08.free")
    with caplog.at_level(logging.WARNING, logger="cgback.test.c08.free"):
        minimize_energy(
            _two_cys_system(),
            ignore_existing=False,
            ca_restraint="free",
            device="cpu",
            logger=logger,
        )
    topo = recorded["topology"]
    pinned = {(a.residue.id, a.name) for a in topo.atoms() if a.index in recorded["particle_masses"]}
    assert ("10", "CA") in pinned
    assert ("11", "CA") not in pinned
    assert "Pinning CA atoms on 1 unmasked" in caplog.text

    # Harmonic restraint: unmasked CA ("10") is pinned and excluded from CustomExternalForce
    caplog.clear()
    recorded = _install_fake_openmm(monkeypatch)
    minimize_energy(
        _two_cys_system(),
        ignore_existing=False,
        ca_restraint=500.0,
        device="cpu",
        logger=logger,
    )
    topo = recorded["topology"]
    pinned = {(a.residue.id, a.name) for a in topo.atoms() if a.index in recorded["particle_masses"]}
    assert ("10", "CA") in pinned
    assert ("11", "CA") not in pinned
    ext_forces = [f for f in recorded["added_forces"] if hasattr(f, "globals") and "k_ca" in f.globals]
    assert len(ext_forces) == 1
    assert len(ext_forces[0].particles) == 1
    res11_ca_idx = next(a.index for a in topo.atoms() if a.residue.id == "11" and a.name == "CA")
    assert ext_forces[0].particles[0][0] == res11_ca_idx

    # When all residues are unmasked, CustomExternalForce is not added at all
    sys_all_unmasked = _two_cys_system()
    sys_all_unmasked.heavy_mask[:] = False
    recorded = _install_fake_openmm(monkeypatch)
    minimize_energy(
        sys_all_unmasked,
        ignore_existing=False,
        ca_restraint=500.0,
        device="cpu",
        logger=None,
    )
    ext_forces_none = [
        f for f in recorded["added_forces"] if hasattr(f, "globals") and "k_ca" in f.globals
    ]
    assert ext_forces_none == []


def test_a2_protonation_residue_names_and_cym_disulfide_skip(monkeypatch):
    recorded = _install_fake_openmm(monkeypatch)
    sys_cym = _two_cys_system()
    sys_cym.protonation_states = np.array(["CYM", "CYX"], dtype=object)

    minimize_energy(sys_cym, device="cpu", logger=None)
    topo = recorded["topology"]
    assert [r.name for r in topo.residues] == ["CYM", "CYX"]
    # SG-SG disulfide must be skipped when either partner is CYM
    bond_pairs = {(a.residue.id, a.name, b.residue.id, b.name) for a, b in topo.bonds}
    assert ("10", "SG", "11", "SG") not in bond_pairs
    assert ("10", "C", "11", "N") in bond_pairs


def test_real_openmm_hetatm_gbn2_and_obc():
    pytest.importorskip("openmm")
    sys_base = cgback.load("tests/data/cg_2lcn.pdb")
    engine = cgback.Backmapper(model="S", device="cpu", seed=42)
    aa_sys = engine.backmap(sys_base)
    aa_sys.hetatm_records = [
        HetatmRecord("ZN", " ", "ZN", "Z", 501, " ", 10.0, 0.0, 0.0, element="ZN")
    ]
    aa_sys.hetatm_coordinates = np.array([[10.0, 0.0, 0.0]], dtype=np.float32)

    for solvent in ("gbn2", "obc"):
        sys_run = aa_sys.clone()
        res = minimize_energy(
            sys_run,
            iterations=25,
            force_field="amber14",
            solvent=solvent,
            hetatm_obstacles=True,
            device="cpu",
        )
        assert res.initial_energy_kj is not None
        assert res.final_energy_kj is not None
        assert np.isfinite(res.final_energy_kj)
        assert res.final_energy_kj <= res.initial_energy_kj
        assert sys_run.check_quality().is_clean
