"""Command-line interface for CGBack."""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import itertools
import logging
import shutil
import sys
import time
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cgback.exceptions import CGBackError, ConfigurationError, InputFileError
from cgback.ui import Reporter, RunSummaryData, paint, plural, thousands

if TYPE_CHECKING:
    from cgback.backmapper import Backmapper
    from cgback.config import BackmapConfig, MinimizationConfig, RefinementConfig
    from cgback.refinement import BackmapReport, QualityReport


def _get_version() -> str:
    try:
        return metadata.version("cgback")
    except metadata.PackageNotFoundError:
        return "0.0.0+unknown"


def _parse_seed(raw: str) -> int | None:
    if raw.strip().lower() == "none":
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid seed value: {raw!r} (expected integer or 'none')"
        ) from exc


def _build_parser() -> argparse.ArgumentParser:
    class CustomHelpFormatter(argparse.HelpFormatter):
        def __init__(self, prog: str) -> None:
            cols = shutil.get_terminal_size((100, 24)).columns
            super().__init__(prog, max_help_position=44, width=min(110, max(60, cols)))

    parser = argparse.ArgumentParser(
        prog="cgback",
        description="CGBack - diffusion-based coarse-grained to all-atom protein backmapping",
        add_help=False,
        formatter_class=CustomHelpFormatter,
    )

    def _o(*flags: str, **kw: Any) -> tuple[tuple[str, ...], dict[str, Any]]:
        return flags, kw

    core_specs = [
        _o("INPUT", metavar="FILE", type=str, help="Input PDB or mmCIF file (supports .gz)"),
        _o("-o", "--output", metavar="FILE", type=str, default="out.pdb", help="Output PDB or mmCIF file (default: out.pdb)"),
        _o("-m", "--model", metavar="MODEL", type=str, choices=["S", "M", "L", "C"], default="M", help="Model size (default: M, choices: S, M, L)"),
        _o("-n", "--num-timesteps", metavar="STEPS", type=int, help="Number of diffusion time steps"),
        _o("-d", "--device", metavar="DEVICE", type=str, default="cpu", help="Compute device: cpu, auto, cuda, cuda:N, mps (default: cpu)"),
        _o("-b", "--batch", metavar="BATCH", type=int, default=1024, help="Max graphs per batch (default: 1024)"),
        _o("--max-edges", metavar="EDGES", type=int, default=None, help="Dynamic edge-budget cap per batch (prevents dense-core OOMs)"),
        _o("--precision", type=str, choices=["fp32", "bf16", "fp16"], default="fp32", help="Inference precision: fp32, bf16, fp16 (default: fp32)"),
        _o("--compile", action="store_true", help="Compile EGNN denoiser with torch.compile"),
        _o("-s", "--seed", metavar="SEED", type=_parse_seed, default=42, help="RNG seed integer or 'none' for random runs; seeded reproducibility holds for a fixed --batch/--max-edges schedule (default: 42)"),
        _o("-k", "--keep", action="store_true", help="Keep intermediate stage files"),
        _o("-i", "--ignore-existing", action="store_true", help="Ignore existing heavy/hydrogen atoms and regenerate all residues from CA"),
        _o("--chain-break-cutoff", metavar="ANGSTROM", type=float, default=4.5, help="CA-CA distance cutoff for chain breaks; 0 disables splitting (default: 4.5)"),
    ]
    traj_specs = [
        _o("--all-models", action="store_true", help="Backmap every MODEL frame in a multi-MODEL PDB/mmCIF file"),
        _o("-t", "--trajectory", metavar="FILE", type=str, default=None, help="MD trajectory file (.xtc, .dcd, .trr, .nc; uses INPUT as topology)"),
        _o("--start", metavar="INT", type=int, default=0, help="Start frame index (default: 0)"),
        _o("--stop", metavar="INT", type=int, default=None, help="Stop frame index (exclusive)"),
        _o("--stride", metavar="INT", type=int, default=1, help="Frame stride (default: 1)"),
        _o("--temporal-coherence", action="store_true", help="SDEdit warm-start each frame from frame t-1 for smooth trajectories"),
        _o("--warm-start-step", metavar="STEP", type=int, default=8, help="Forward-noise step for --temporal-coherence (default: 8)"),
        _o("--num-samples", metavar="K", type=int, default=1, help="Generate K independent conformations into a multi-MODEL output (default: 1)"),
    ]
    ref_specs = [
        _o("--fix-structure-model", metavar="MODEL", type=str, choices=["S", "M", "L", "C"], default=None, help="Model size for refinement (default: inherits --model)"),
        _o("--fix-structure-max-iterations", metavar="NUMBER", type=int, default=1000, help="Max refinement iterations (default: 1000)"),
        _o("--no-guided-fixing", action="store_true", help="Disable differentiable obstacle/peptide guidance during refinement"),
        _o("--guidance-strength", metavar="FLOAT", type=float, default=0.25, help="Obstacle/peptide guidance strength during refinement (default: 0.25)"),
        _o("--skip-fix-structure", action="store_true", help="Skip structure refinement"),
        _o("--skip-fix-structure-clashes", action="store_true", help="Skip clash detection during refinement"),
        _o("--skip-fix-structure-hetatm", action="store_true", help="Skip HETATM obstacle clash detection during refinement"),
        _o("--skip-sampling", action="store_true", help="Skip diffusion sampling for heavy atom positions"),
        _o("--skip-add-hydrogen", action="store_true", help="Skip adding hydrogen atoms (still places C-term OXT)"),
        _o("--check-only", action="store_true", help="Validate structure quality and exit without modifying coordinates"),
        _o("--report", metavar="FILE", type=str, default=None, help="Write JSON quality & timing report to FILE"),
        _o("--strict", action="store_true", help="Exit non-zero if unresolved artifacts remain after refinement (or in --check-only)"),
    ]
    min_specs = [
        _o("-e", "--energy-minimization", action="store_true", help="Perform OpenMM energy minimization (requires OpenMM extra)"),
        _o("--energy-minimization-device", metavar="DEVICE", type=str, choices=["auto", "cpu", "cuda", "opencl"], default="auto", help="OpenMM platform: auto, cpu, cuda, opencl (default: auto)"),
        _o("--energy-minimization-force-field", metavar="FF", type=str, choices=["amber14", "amber99sbildn"], default="amber14", help="Protein force field: amber14, amber99sbildn (default: amber14)"),
        _o("--energy-minimization-solvent", metavar="SOLVENT", type=str, choices=["gbn2", "obc", "vacuum"], default="gbn2", help="Implicit solvent model: gbn2, obc, vacuum (default: gbn2)"),
        _o("--energy-minimization-cutoff", metavar="ANGSTROM", type=float, default=30.0, help="Non-bonded cutoff in Angstroms (default: 30.0)"),
        _o("--energy-minimization-tolerance", metavar="TOL", type=float, default=10.0, help="RMS force convergence tolerance in kJ/(mol*nm) (default: 10.0)"),
        _o("--energy-minimization-max-iterations", metavar="NUMBER", type=int, default=0, help="Max OpenMM minimization iterations; 0 = unlimited (default: 0)"),
        _o("--energy-minimization-log-interval", metavar="NUMBER", type=int, default=50, help="Progress logging interval for minimization (default: 50)"),
        _o("--energy-minimization-ignore-existing", action="store_true", help="Do not pin existing non-CA atoms during minimization (CA controlled by --energy-minimization-ca-restraint)"),
        _o("--energy-minimization-ca-restraint", metavar="MODE", type=str, default="frozen", help="CA control during minimization: 'frozen' (mass 0), 'free', or harmonic K in kJ/(mol*nm^2) (default: frozen)"),
        _o("--energy-minimization-pbc", action="store_true", help="Use periodic boundary conditions from CRYST1 / mmCIF _cell"),
        _o("--energy-minimization-no-hetatm-obstacles", action="store_true", help="Disable frozen repulsive steric spheres for HETATM obstacles during minimization"),
    ]
    ui_specs = [
        _o("-v", "--verbose", action="store_true", help="Verbose stage & iteration details"),
        _o("-q", "--quiet", action="store_true", help="Compact single-line summary"),
        _o("--no-color", action="store_true", help="Disable ANSI colors"),
        _o("--ascii", action="store_true", help="Use ASCII glyphs instead of Unicode"),
        _o("--version", action="version", version=_get_version(), help="Show version and exit"),
        _o("-h", "--help", action="help", default=argparse.SUPPRESS, help="Display this help message and exit"),
    ]
    hidden_specs = [
        _o("--debug", action="store_true", help=argparse.SUPPRESS),
        _o("--custom-model-checkpoint-path", metavar="FILE", type=str, help=argparse.SUPPRESS),
        _o("--custom-model-num-timesteps", metavar="NUMBER", type=int, help=argparse.SUPPRESS),
        _o("--custom-model-num-layers", metavar="NUMBER", type=int, help=argparse.SUPPRESS),
        _o("--custom-model-dim-hidden", metavar="NUMBER", type=int, help=argparse.SUPPRESS),
        _o("--custom-model-cutoff", metavar="NUMBER", type=float, help=argparse.SUPPRESS),
    ]

    for group_title, specs in (
        (None, core_specs),
        ("Trajectories & Ensembles", traj_specs),
        ("Structure Refinement & Quality Control", ref_specs),
        ("OpenMM Energy Minimization", min_specs),
        ("Output & Display", ui_specs),
        (None, hidden_specs),
    ):
        target: argparse._ActionsContainer = (
            parser if group_title is None else parser.add_argument_group(group_title)
        )
        for flags, kwargs in specs:
            target.add_argument(*flags, **kwargs)
    return parser


class _ReporterLogHandler(logging.Handler):
    """Routes cgback logger messages cleanly through the isolf-style Reporter."""

    def __init__(self, reporter: Reporter, *, verbose: bool, debug: bool) -> None:
        super().__init__()
        self._reporter = reporter
        self._verbose = verbose
        self._debug = debug

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if record.levelno >= logging.ERROR:
            return
        if record.levelno >= logging.WARNING:
            self._reporter.warn(msg)
        elif self._debug and record.levelno == logging.DEBUG:
            self._reporter.info_row("debug", msg, force=True)
        elif self._verbose and record.levelno == logging.INFO:
            if (msg.startswith("Iteration:") and " | Ring:" in msg) or msg.startswith("Regenerating "):
                return
            if msg.startswith("Number of residues with rings") or msg.startswith("Number of chiral centers"):
                return
            if msg in ("Fixing structure artifacts finished",):
                return
            self._reporter.info_row("info", msg)


def _dim_time(elapsed: float, color: bool) -> str:
    return paint(f"({elapsed:.2f}s)", "2", color)


def _quality_counts_str(q: QualityReport, sep: str, *, include_ca: bool = False) -> str:
    bond_part = f"{sep}{q.num_bond_errors} bond" if q.num_bond_errors > 0 else ""
    ca_part = (
        f"{sep}{q.num_unfixable_ca_clashes} unfixable CA"
        if include_ca and q.num_unfixable_ca_clashes > 0
        else ""
    )
    return (
        f"{plural(q.num_clashes, 'clash', 'clashes')}{sep}"
        f"{plural(q.num_ring_penetrations, 'ring')}{sep}"
        f"{q.num_chirality_errors} chiral{sep}{q.num_peptide_errors} peptide"
        f"{bond_part}{ca_part}"
    )


def _build_next_hint(
    q: QualityReport,
    *,
    model: str,
    refinement_enabled: bool,
) -> str | None:
    if q.is_clean:
        return None
    suggestions: list[str] = []
    if q.total_artifacts > 0:
        if refinement_enabled:
            if model != "L":
                suggestions.append("try --model L or higher --fix-structure-max-iterations")
            else:
                suggestions.append("try higher --fix-structure-max-iterations")
        else:
            suggestions.append("enable structure refinement (omit --skip-fix-structure)")
        if q.num_bond_errors > 0:
            suggestions.append("check input backbone geometry for bond-length errors")
    if q.num_unfixable_ca_clashes > 0:
        suggestions.append("inspect input CA/HETATM coordinates for unfixable CA clashes")
    return "; ".join(suggestions) if suggestions else None


def _format_write_section(
    files: list[tuple[str, Path]], *, verbose: bool
) -> tuple[str, list[tuple[str, str]]]:
    """Group written paths cleanly: show shared non-cwd directory in header + bare names in rows."""
    if not files:
        return "", []
    parents = {p.parent for _, p in files}
    if len(parents) == 1:
        parent_str = str(next(iter(parents)))
        if parent_str in ("", "."):
            return "", [(role, p.name) for role, p in files]
        if verbose:
            return parent_str, [(role, str(p)) for role, p in files]
        return parent_str, [(role, p.name) for role, p in files]
    return "", [(role, str(p)) for role, p in files]


def _summary_from_report(
    output_label: str,
    source: BackmapReport | QualityReport,
    *,
    num_frames: int = 1,
    timings_s: dict[str, float] | None = None,
    check_only: bool = False,
    next_hint: str | None = None,
) -> RunSummaryData:
    from cgback.refinement import QualityReport

    if isinstance(source, QualityReport):
        q = source
        rep: BackmapReport | None = None
    else:
        q = source.quality
        rep = source
    return RunSummaryData(
        output_label=output_label,
        chains=q.num_chains,
        residues=q.num_residues,
        heavy_atoms=q.num_heavy_atoms,
        hydrogen_atoms=q.num_hydrogen_atoms,
        hetatms=q.num_hetatm_records,
        disulfides=q.num_disulfide_bonds,
        total_artifacts=q.total_artifacts,
        clashes=q.num_clashes,
        ring_penetrations=q.num_ring_penetrations,
        chirality_errors=q.num_chirality_errors,
        peptide_errors=q.num_peptide_errors,
        model=rep.model if rep is not None else None,
        device=rep.device if rep is not None else "cpu",
        precision=rep.precision if rep is not None else "fp32",
        seed=rep.seed if rep is not None else None,
        num_frames=rep.num_frames if rep is not None else num_frames,
        timings_s=rep.timings_s if rep is not None else (timings_s or {}),
        check_only=check_only,
        minimization_ran=rep.minimization_ran if rep is not None else False,
        initial_energy_kj=rep.minimization_initial_energy_kj if rep is not None else None,
        final_energy_kj=rep.minimization_final_energy_kj if rep is not None else None,
        next_hint=next_hint,
        bond_errors=q.num_bond_errors,
        unfixable_ca_clashes=q.num_unfixable_ca_clashes,
    )


def _emit_outputs_and_summary(
    reporter: Reporter,
    *,
    output_label: str,
    source: BackmapReport | QualityReport,
    report_path: Path | None,
    written_paths: list[tuple[str, Path]],
    verbose: bool,
    dot: str,
    intermediate_files: Sequence[str] = (),
    num_frames: int = 1,
    timings_s: dict[str, float] | None = None,
    check_only: bool = False,
    next_hint: str | None = None,
) -> None:
    if report_path is not None:
        source.write_json(report_path)
        written_paths.append(("report", report_path))
    tdir, wrows = _format_write_section(written_paths, verbose=verbose)
    if intermediate_files:
        inter_names = [Path(p).name for p in intermediate_files]
        if len(inter_names) <= 3 or verbose:
            wrows.append(("keep", f" {dot} ".join(inter_names)))
        else:
            wrows.append(("keep", f"{len(inter_names)} files ({inter_names[0]} .. {inter_names[-1]})"))
    reporter.write_section(wrows, target_dir=tdir)
    reporter.summary(
        _summary_from_report(
            output_label,
            source,
            num_frames=num_frames,
            timings_s=timings_s,
            check_only=check_only,
            next_hint=next_hint,
        )
    )


def _validate_cli_args(args: argparse.Namespace, is_trajectory: bool) -> None:
    if args.num_samples < 1:
        raise ConfigurationError(f"--num-samples must be >= 1, got {args.num_samples}")
    if args.num_samples > 1 and is_trajectory:
        raise ConfigurationError(
            "--num-samples > 1 cannot be combined with --all-models or -t/--trajectory."
        )
    if args.temporal_coherence and not is_trajectory:
        raise ConfigurationError(
            "--temporal-coherence requires --all-models or -t/--trajectory."
        )
    if args.check_only:
        if args.num_samples != 1:
            raise ConfigurationError("--check-only cannot be combined with --num-samples > 1.")
        if args.temporal_coherence:
            raise ConfigurationError("--check-only cannot be combined with --temporal-coherence.")
    if args.warm_start_step <= 0:
        raise ConfigurationError(f"--warm-start-step must be > 0, got {args.warm_start_step}")
    from cgback.config import is_non_negative_number

    if not is_non_negative_number(args.chain_break_cutoff):
        raise ConfigurationError(
            f"chain_break_cutoff must be >= 0, got {args.chain_break_cutoff!r}."
        )
    if args.start < 0:
        raise ConfigurationError(f"--start must be >= 0, got {args.start}")
    if args.stride < 1:
        raise ConfigurationError(f"--stride must be >= 1, got {args.stride}")
    if args.stop is not None and args.stop < 0:
        raise ConfigurationError(f"--stop must be >= 0 or None, got {args.stop}")
    if args.trajectory is not None:
        traj_p = Path(args.trajectory)
        if not traj_p.exists():
            raise InputFileError(f"Trajectory file not found: '{traj_p}'")
        if traj_p.is_dir():
            raise InputFileError(f"Trajectory path is a directory: '{traj_p}'")


def _build_configs(args: argparse.Namespace) -> tuple[BackmapConfig, RefinementConfig, MinimizationConfig]:
    from cgback.config import (
        BackmapConfig,
        CustomModelConfig,
        MinimizationConfig,
        RefinementConfig,
        parse_ca_restraint,
    )

    custom_cfg: CustomModelConfig | None = None
    if args.model == "C" or args.fix_structure_model == "C":
        custom_fields = (
            ("--custom-model-checkpoint-path", args.custom_model_checkpoint_path),
            ("--custom-model-num-timesteps", args.custom_model_num_timesteps),
            ("--custom-model-num-layers", args.custom_model_num_layers),
            ("--custom-model-dim-hidden", args.custom_model_dim_hidden),
            ("--custom-model-cutoff", args.custom_model_cutoff),
        )
        missing = [name for name, val in custom_fields if val is None]
        if missing:
            raise ConfigurationError("Model 'C' requires: " + ", ".join(missing))
        custom_cfg = CustomModelConfig(
            checkpoint_path=Path(args.custom_model_checkpoint_path),
            num_timesteps=args.custom_model_num_timesteps,
            num_layers=args.custom_model_num_layers,
            dim_hidden=args.custom_model_dim_hidden,
            cutoff=args.custom_model_cutoff,
        )

    ref_cfg = RefinementConfig(
        enabled=not args.skip_fix_structure,
        model=args.fix_structure_model,
        max_iterations=args.fix_structure_max_iterations,
        check_clashes=not args.skip_fix_structure_clashes,
        check_hetatm=not args.skip_fix_structure_hetatm,
        guided=not args.no_guided_fixing,
        guidance_strength=args.guidance_strength,
        strict=args.strict,
    )
    min_cfg = MinimizationConfig(
        enabled=args.energy_minimization,
        device=args.energy_minimization_device,
        force_field=args.energy_minimization_force_field,
        solvent=args.energy_minimization_solvent,
        cutoff=args.energy_minimization_cutoff,
        tolerance=args.energy_minimization_tolerance,
        max_iterations=args.energy_minimization_max_iterations,
        log_interval=args.energy_minimization_log_interval,
        ignore_existing=args.energy_minimization_ignore_existing,
        ca_restraint=parse_ca_restraint(args.energy_minimization_ca_restraint),
        pbc=args.energy_minimization_pbc,
        hetatm_obstacles=not args.energy_minimization_no_hetatm_obstacles,
    )
    cfg = BackmapConfig(
        model=args.model,
        num_timesteps=args.num_timesteps,
        device=args.device,
        batch_size=args.batch,
        max_edges=args.max_edges,
        precision=args.precision,
        compile_model=args.compile,
        seed=args.seed,
        ignore_existing=args.ignore_existing,
        skip_sampling=args.skip_sampling,
        skip_add_hydrogen=args.skip_add_hydrogen,
        keep_intermediate_files=args.keep,
        chain_break_cutoff=args.chain_break_cutoff,
        refinement=ref_cfg,
        minimization=min_cfg,
        custom_model=custom_cfg,
    )
    return cfg, ref_cfg, min_cfg


def _run_check_only(
    args: argparse.Namespace,
    in_path: Path,
    report_path: Path | None,
    is_trajectory: bool,
    reporter: Reporter,
    cli_logger: logging.Logger,
    sep: str,
    dot: str,
) -> None:
    from cgback.refinement import _is_worse_quality, check_quality

    check_clashes = not args.skip_fix_structure_clashes
    check_hetatm = not args.skip_fix_structure_hetatm

    buffered_records: list[logging.LogRecord] = []

    class _BufHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            buffered_records.append(record)

    buf_logger = logging.getLogger("cgback.cli.check_load")
    buf_logger.handlers.clear()
    buf_logger.propagate = False
    buf_logger.setLevel(cli_logger.level)
    buf_logger.addHandler(_BufHandler())

    def _flush_header() -> None:
        reporter.header()
        reporter.section("Check")
        for rec in buffered_records:
            cli_logger.handle(rec)

    if is_trajectory:
        from cgback.trajectory import iter_trajectory_frames

        traj_label = Path(args.trajectory).name if args.trajectory else in_path.name
        t0 = time.perf_counter()
        frame_iter = iter(
            iter_trajectory_frames(
                in_path,
                trajectory_path=args.trajectory,
                start=args.start,
                stop=args.stop,
                stride=args.stride,
                chain_break_cutoff=args.chain_break_cutoff,
                logger=buf_logger,
            )
        )
        first_item = next(frame_iter, None)
        if first_item is None:
            raise InputFileError("Selected trajectory slice contains zero frames.")

        _flush_header()
        num_frames = 0
        worst_q: QualityReport | None = None
        with reporter.spin(f"checking frames from {traj_label}") as sp:
            for _frame_idx, frame_sys in itertools.chain([first_item], frame_iter):
                if args.ignore_existing:
                    from cgback.system import apply_ignore_existing

                    apply_ignore_existing(frame_sys)
                fq = check_quality(frame_sys, check_clashes=check_clashes, check_hetatm=check_hetatm)
                num_frames += 1
                if _is_worse_quality(fq, worst_q):
                    worst_q = fq
                sp.update(f"frame {num_frames} {dot} artifacts {fq.total_artifacts}")
        assert worst_q is not None
        q = worst_q
        t_check = time.perf_counter() - t0
        timings_check = {"check": round(t_check, 4)}
        reporter.ok(
            "input",
            f"{traj_label}{sep}{plural(num_frames, 'frame')}{sep}"
            f"{plural(q.num_chains, 'chain')}{sep}{plural(q.num_residues, 'residue')}{sep}"
            f"{plural(q.num_heavy_atoms + q.num_hydrogen_atoms, 'atom')} "
            f"{_dim_time(t_check, reporter.color)}",
        )
    else:
        from cgback.parser import load_systems_from_path

        t0 = time.perf_counter()
        try:
            sys_in = load_systems_from_path(
                in_path,
                logger=buf_logger,
                all_models=False,
                chain_break_cutoff=args.chain_break_cutoff,
            )[0]
        except FileNotFoundError as exc:
            raise InputFileError(f"No such file or directory: '{in_path}'") from exc
        if len(sys_in) == 0:
            raise InputFileError(f"Input file contains no valid residues: '{in_path}'")
        t_load = time.perf_counter() - t0

        _flush_header()
        with reporter.spin(f"checking {in_path.name}"):
            if args.ignore_existing:
                from cgback.system import apply_ignore_existing

                apply_ignore_existing(sys_in)
            t1 = time.perf_counter()
            q = check_quality(sys_in, check_clashes=check_clashes, check_hetatm=check_hetatm)
            t_check = time.perf_counter() - t1

        num_frames = 1
        timings_check = {"load": round(t_load, 4), "check": round(t_check, 4)}
        reporter.ok(
            "input",
            f"{in_path.name}{sep}{plural(q.num_chains, 'chain')}{sep}"
            f"{plural(q.num_residues, 'residue')}{sep}"
            f"{plural(q.num_heavy_atoms + q.num_hydrogen_atoms, 'atom')} "
            f"{_dim_time(t_load, reporter.color)}",
        )

    reporter.status(
        "quality",
        f"{_quality_counts_str(q, sep, include_ca=True)} {_dim_time(t_check, reporter.color)}",
        ok=q.is_clean,
    )
    _emit_outputs_and_summary(
        reporter,
        output_label=in_path.name,
        source=q,
        report_path=report_path,
        written_paths=[],
        verbose=args.verbose,
        dot=dot,
        num_frames=num_frames,
        timings_s=timings_check,
        check_only=True,
    )
    if args.strict and not q.is_clean:
        if q.total_artifacts > 0:
            msg = f"Structure check found {plural(q.total_artifacts, 'artifact')}."
            if q.num_unfixable_ca_clashes > 0:
                msg += (
                    f" ({plural(q.num_unfixable_ca_clashes, 'unfixable CA clash', 'unfixable CA clashes')})"
                )
        else:
            msg = (
                f"Structure check found "
                f"{plural(q.num_unfixable_ca_clashes, 'unfixable CA clash', 'unfixable CA clashes')}."
            )
        raise CGBackError(msg)


def _run_trajectory(
    args: argparse.Namespace,
    engine: Backmapper,
    cfg: BackmapConfig,
    ref_cfg: RefinementConfig,
    in_path: Path,
    out_path: Path,
    report_path: Path | None,
    reporter: Reporter,
    sep: str,
    dot: str,
) -> None:
    traj_label = Path(args.trajectory).name if args.trajectory else in_path.name
    reporter.section("Trajectory")
    spinner = reporter.spin(f"backmapping frames from {traj_label}")

    def _on_frame(cur_f: int, tot_f: int, rep: BackmapReport) -> None:
        frame_label = f"frame {cur_f}/{tot_f}" if tot_f > 0 else f"frame {cur_f}"
        spinner.update(
            f"{frame_label} {dot} iter {rep.refinement_iterations} {dot} "
            f"artifacts {rep.quality.total_artifacts}"
        )
        if args.verbose:
            reporter.info_row(
                f"frame {cur_f}",
                f"{plural(rep.refinement_iterations, 'iter', 'iter')}{sep}"
                f"{plural(rep.quality.total_artifacts, 'artifact')}",
            )

    try:
        frames, report = engine.backmap_trajectory(
            in_path,
            out_path,
            trajectory_path=args.trajectory,
            start=args.start,
            stop=args.stop,
            stride=args.stride,
            temporal_coherence=args.temporal_coherence,
            warm_start_step=args.warm_start_step,
            on_frame=_on_frame,
        )
    finally:
        spinner.finish()

    q = report.quality
    used_warm_step = (
        report.warm_start_step_used
        if report.warm_start_step_used is not None
        else args.warm_start_step
    )
    coh_txt = f"{sep}SDEdit t={used_warm_step}" if args.temporal_coherence else ""
    reporter.status(
        "frames",
        f"{traj_label}{sep}{plural(len(frames), 'frame')}{sep}"
        f"{plural(q.num_residues, 'residue')}{sep}"
        f"model {cfg.model}{sep}{engine.device}{coh_txt} "
        f"{_dim_time(sum(report.timings_s.values()), reporter.color)}",
        ok=q.is_clean and report.refinement_converged,
    )
    _emit_outputs_and_summary(
        reporter,
        output_label=out_path.name,
        source=report,
        report_path=report_path,
        written_paths=[("structure", out_path)],
        verbose=args.verbose,
        dot=dot,
        next_hint=_build_next_hint(q, model=cfg.model, refinement_enabled=ref_cfg.enabled),
    )


def _run_single(
    args: argparse.Namespace,
    engine: Backmapper,
    cfg: BackmapConfig,
    ref_cfg: RefinementConfig,
    min_cfg: MinimizationConfig,
    in_path: Path,
    out_path: Path,
    report_path: Path | None,
    reporter: Reporter,
    sep: str,
    dot: str,
) -> None:
    reporter.section("Input")
    active_spinner = None
    backmap_section_printed = False

    def _dt(elapsed: float) -> str:
        return _dim_time(elapsed, reporter.color)

    try:
        active_spinner = reporter.spin(f"loading {in_path.name}")

        def _on_stage(stage: str, info: dict[str, Any]) -> None:
            nonlocal active_spinner, backmap_section_printed
            if active_spinner is not None:
                active_spinner.finish()
                active_spinner = None
            if stage == "load":
                het_part = f"{sep}{thousands(info['hetatms'])} HETATM" if info["hetatms"] else ""
                reporter.ok(
                    "load",
                    f"{in_path.name}{sep}{plural(info['chains'], 'chain')}{sep}"
                    f"{plural(info['residues'], 'residue')}{het_part} {_dt(info['elapsed'])}",
                )
                reporter.section("Backmap")
                backmap_section_printed = True
                if args.num_samples > 1:
                    active_spinner = reporter.spin(
                        f"sampling 1/{args.num_samples} with model {cfg.model} on {engine.device}"
                    )
                elif not cfg.skip_sampling:
                    active_spinner = reporter.spin(
                        f"sampling with model {cfg.model} on {engine.device}"
                    )
            elif stage == "sample":
                if not backmap_section_printed:
                    reporter.section("Backmap")
                    backmap_section_printed = True
                n_s = info["sampled_residues"]
                if cfg.skip_sampling:
                    reporter.ok("sample", f"skipped {_dt(info['elapsed'])}")
                elif n_s == 0:
                    reporter.ok("sample", f"0 missing residues {_dt(info['elapsed'])}")
                else:
                    reporter.ok(
                        "sample",
                        f"model {info['model']}{sep}{info['device']}{sep}"
                        f"{plural(n_s, 'residue')} {_dt(info['elapsed'])}",
                    )
                if not cfg.skip_add_hydrogen:
                    active_spinner = reporter.spin("placing hydrogens and OXT")
            elif stage == "hydrogens":
                if info["skipped"]:
                    reporter.ok("hydrogens", f"skipped (OXT placed) {_dt(info['elapsed'])}")
                else:
                    reporter.ok(
                        "hydrogens",
                        f"{thousands(info['num_hydrogens'])} H placed {_dt(info['elapsed'])}",
                    )
                if ref_cfg.enabled:
                    active_spinner = reporter.spin("refining structure")
            elif stage == "refine":
                q_s = info["quality"]
                if info["skipped"]:
                    reporter.ok("refine", f"skipped {_dt(info['elapsed'])}")
                else:
                    reporter.status(
                        "refine",
                        f"{info['iterations']} iter{sep}{_quality_counts_str(q_s, sep)} "
                        f"{_dt(info['elapsed'])}",
                        ok=bool(info["converged"]) and q_s.is_clean,
                    )
                if min_cfg.enabled:
                    active_spinner = reporter.spin(
                        f"minimizing ({min_cfg.force_field} + {min_cfg.solvent})"
                    )
            elif stage == "minimize":
                if info["ran"]:
                    e0, e1 = info.get("initial_energy_kj"), info.get("final_energy_kj")
                    e_str = (
                        f"{sep}{e0:,.0f} {reporter.glyphs.arrow} {e1:,.0f} kJ/mol"
                        if (e0 is not None and e1 is not None)
                        else ""
                    )
                    reporter.ok(
                        "minimize",
                        f"{info['force_field']} + {info['solvent']} ({info['platform']}){e_str} "
                        f"{_dt(info['elapsed'])}",
                    )
                else:
                    reporter.status("minimize", f"skipped {_dt(info['elapsed'])}", ok=False)

        def _on_batch_step(b_idx: int, b_tot: int, cur_s: int, tot_s: int) -> None:
            if active_spinner is not None:
                active_spinner.update(
                    f"denoising batch {b_idx}/{b_tot} {dot} step {cur_s}/{tot_s}"
                )

        def _on_refine_iter(it_info: dict[str, Any]) -> None:
            if active_spinner is not None:
                b_str = f" B:{it_info['bad_bonds']}" if "bad_bonds" in it_info else ""
                active_spinner.update(
                    f"refining iter {it_info['iteration']} {dot} "
                    f"C:{it_info['bad_clashes']} R:{it_info['bad_rings']} "
                    f"X:{it_info['bad_chiral']} P:{it_info['bad_peptide']}{b_str}"
                )
            if args.verbose:
                b_score = f" {dot} bond {it_info['bond_score']:6.2f}%" if "bond_score" in it_info else ""
                reporter.info_row(
                    f"refine #{it_info['iteration']}",
                    f"ring {it_info['ring_score']:6.2f}% {dot} "
                    f"clash {it_info['clash_score']:6.2f}% {dot} "
                    f"chiral {it_info['chirality_score']:6.2f}% {dot} "
                    f"pep {it_info['peptide_score']:6.2f}%{b_score}",
                )

        def _on_sample(cur_k: int, tot_k: int, rep_k: BackmapReport) -> None:
            if active_spinner is not None:
                active_spinner.update(
                    f"sample {cur_k}/{tot_k} {dot} iter {rep_k.refinement_iterations} {dot} "
                    f"artifacts {rep_k.quality.total_artifacts}"
                )
            if args.verbose:
                reporter.info_row(
                    f"sample {cur_k}",
                    f"{rep_k.refinement_iterations} iter{sep}"
                    f"{plural(rep_k.quality.total_artifacts, 'artifact')}",
                )

        engine.backmap_file(
            in_path,
            out_path,
            num_samples=args.num_samples,
            on_stage=_on_stage,
            on_batch_step=_on_batch_step,
            on_refine_iter=_on_refine_iter,
            on_sample=_on_sample,
        )
    finally:
        if active_spinner is not None:
            active_spinner.finish()

    assert engine.last_report is not None
    report = engine.last_report
    q = report.quality

    if args.num_samples > 1:
        reporter.status(
            "samples",
            f"{plural(args.num_samples, 'sample')}{sep}model {cfg.model}{sep}{engine.device}"
            f"{sep}{report.refinement_iterations} total iter {_dt(sum(report.timings_s.values()))}",
            ok=q.is_clean and report.refinement_converged,
        )

    _emit_outputs_and_summary(
        reporter,
        output_label=out_path.name,
        source=report,
        report_path=report_path,
        written_paths=[("structure", out_path)],
        verbose=args.verbose,
        dot=dot,
        intermediate_files=report.intermediate_files,
        next_hint=_build_next_hint(q, model=cfg.model, refinement_enabled=ref_cfg.enabled),
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    reporter = Reporter(
        version=_get_version(),
        stream=sys.stderr,
        color=False if args.no_color else None,
        unicode_mode=not args.ascii,
        quiet=args.quiet,
        verbose=args.verbose or args.debug,
    )

    cli_logger = logging.getLogger("cgback.cli")
    cli_logger.handlers.clear()
    cli_logger.propagate = False
    cli_logger.setLevel(
        logging.DEBUG if args.debug else (logging.INFO if args.verbose else logging.WARNING)
    )
    cli_logger.addHandler(
        _ReporterLogHandler(reporter, verbose=args.verbose or args.debug, debug=args.debug)
    )

    dot = reporter.glyphs.dot
    sep = f" {paint(dot, '2', reporter.color)} "

    try:
        from cgback.config import validate_input_path, validate_output_path, validate_report_path

        in_path = validate_input_path(args.INPUT)
        if not in_path.exists():
            raise InputFileError(f"No such file or directory: '{in_path}'")
        if in_path.is_dir():
            raise InputFileError(f"Input path is a directory: '{in_path}'")

        report_path = validate_report_path(args.report) if args.report is not None else None
        if report_path is not None and report_path.resolve() == in_path.resolve():
            raise ConfigurationError(
                f"Report path cannot be the same as input path: '{report_path}'."
            )

        is_trajectory = bool(args.all_models or args.trajectory is not None)
        _validate_cli_args(args, is_trajectory)

        if args.check_only:
            _run_check_only(
                args, in_path, report_path, is_trajectory, reporter, cli_logger, sep, dot
            )
            return

        out_path = validate_output_path(args.output)
        if report_path is not None and report_path.resolve() == out_path.resolve():
            raise ConfigurationError(
                f"Report path cannot be the same as output path: '{report_path}'."
            )

        cfg, ref_cfg, min_cfg = _build_configs(args)
        reporter.header()
        from cgback.backmapper import Backmapper

        engine = Backmapper(config=cfg, logger=cli_logger)

        if is_trajectory:
            _run_trajectory(
                args, engine, cfg, ref_cfg, in_path, out_path, report_path, reporter, sep, dot
            )
        else:
            _run_single(
                args,
                engine,
                cfg,
                ref_cfg,
                min_cfg,
                in_path,
                out_path,
                report_path,
                reporter,
                sep,
                dot,
            )
    except KeyboardInterrupt:
        reporter.error("Interrupted")
        sys.exit(130)
    except (CGBackError, InputFileError, Exception) as exc:
        reporter.error(str(exc))
        if args.debug:
            traceback.print_exc(file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
