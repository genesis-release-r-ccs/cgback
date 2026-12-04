import argparse
import importlib.metadata as metadata
import sys
import traceback
from collections.abc import Sequence

from cgback.backmapper import (
    Backmapper,
    CGBackError,
    validate_input_path,
    validate_output_path,
)


def _get_version() -> str:
    try:
        return metadata.version("cgback")
    except metadata.PackageNotFoundError:
        return "0.0.0+unknown"


def _build_parser() -> argparse.ArgumentParser:
    class CustomHelpFormatter(argparse.HelpFormatter):
        def __init__(self, prog: str) -> None:
            super().__init__(prog, max_help_position=100, width=130)

    parser = argparse.ArgumentParser(
        description="CGBack is a tool for backmapping coarse-grained structures into all-atom models",
        add_help=False,
        formatter_class=CustomHelpFormatter,
    )
    parser.add_argument("INPUT", metavar="FILE", type=str, help="Input PDB or CIF file")
    parser.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        type=str,
        default="out.pdb",
        help="Output PDB or CIF file (default: out.pdb)",
    )
    parser.add_argument(
        "-m",
        "--model",
        metavar="MODEL",
        type=str,
        choices=["S", "M", "L", "C"],
        default="M",
        help="Model size (default: M, choices=['S', 'M', 'L'])",
    )
    parser.add_argument(
        "-n", "--num-timesteps", metavar="STEPS", type=int, help="Number of diffusion time steps"
    )
    parser.add_argument(
        "-d",
        "--device",
        metavar="DEVICE",
        type=str,
        choices=["cpu", "cuda", "mps"],
        default="cpu",
        help="Device to use (default: cpu, choices=['cpu', 'cuda', 'mps'])",
    )
    parser.add_argument(
        "-b", "--batch", metavar="BATCH", type=int, default=1024, help="Batch size (default: 1024)"
    )
    parser.add_argument(
        "-s", "--seed", metavar="SEED", type=int, default=42, help="Seed for RNG (default: 42)"
    )
    parser.add_argument("-k", "--keep", action="store_true", help="Keep intermediate files")
    parser.add_argument(
        "-e",
        "--energy-minimization",
        action="store_true",
        help="Perform energy minimization (requires OpenMM support)",
    )
    parser.add_argument(
        "-i",
        "--ignore-existing",
        action="store_true",
        help="Ignore existing backmapped residues in the structure",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    parser.add_argument(
        "-h",
        "--help",
        action="help",
        default=argparse.SUPPRESS,
        help="Display this help message and exit",
    )
    parser.add_argument(
        "--fix-structure-model",
        metavar="MODEL",
        type=str,
        choices=["S", "M", "L"],
        default="M",
        help="Model size for fixing structure artifacts (default: M, choices=['S', 'M', 'L'])",
    )
    parser.add_argument(
        "--fix-structure-max-iterations",
        metavar="NUMBER",
        type=int,
        default=1000,
        help="Max number of iterations for fixing structure artifacts (default: 1000)",
    )
    parser.add_argument(
        "--energy-minimization-device",
        metavar="DEVICE",
        type=str,
        choices=["auto", "cpu", "cuda", "opencl"],
        default="auto",
        help="Device for minimization (default: auto, choices=['auto', 'cpu', 'cuda', 'opencl'])",
    )
    parser.add_argument(
        "--energy-minimization-cutoff",
        metavar="NUMBER",
        type=float,
        default=30.0,
        help="Cutoff distance in angstroms (default: 30.0)",
    )
    parser.add_argument(
        "--energy-minimization-tolerance",
        metavar="NUMBER",
        type=float,
        default=10.0,
        help="Tolerance in kJ/mol for OpenMM energy minimization (default: 10.0)",
    )
    parser.add_argument(
        "--energy-minimization-max-iterations",
        metavar="NUMBER",
        type=int,
        default=0,
        help="Max number of iterations for OpenMM energy minimization (default: 0)",
    )
    parser.add_argument(
        "--energy-minimization-log-interval",
        metavar="NUMBER",
        type=int,
        default=50,
        help="Frequency for logging energy minimization progress (default: 50)",
    )
    parser.add_argument(
        "--energy-minimization-ignore-existing",
        action="store_true",
        help="Avoid fixing positions of existing residues during energy minimization",
    )
    parser.add_argument(
        "--skip-sampling",
        action="store_true",
        help="Skip sampling for regenerating heavy atom positions",
    )
    parser.add_argument(
        "--skip-add-hydrogen", action="store_true", help="Skip adding hydrogen atoms"
    )
    parser.add_argument(
        "--skip-fix-structure", action="store_true", help="Skip fixing structure artifacts"
    )
    parser.add_argument(
        "--skip-fix-structure-clashes",
        action="store_true",
        help="Skip fixing clashes during refinement",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=_get_version(),
        help="Show version and exit",
    )
    parser.add_argument("--debug", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--custom-model-checkpoint-path", metavar="FILE", type=str, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--custom-model-num-timesteps", metavar="NUMBER", type=int, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--custom-model-num-layers", metavar="NUMBER", type=int, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--custom-model-dim-hidden", metavar="NUMBER", type=int, help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--custom-model-cutoff", metavar="NUMBER", type=float, help=argparse.SUPPRESS
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        validate_output_path(args.output)
        validate_input_path(args.INPUT)

        app = Backmapper(
            model=args.model,
            num_timesteps=args.num_timesteps,
            device=args.device,
            batch=args.batch,
            seed=args.seed,
            keep=args.keep,
            energy_minimization=args.energy_minimization,
            ignore_existing=args.ignore_existing,
            verbose=args.verbose,
            debug=args.debug,
            fix_structure_model=args.fix_structure_model,
            fix_structure_max_iterations=args.fix_structure_max_iterations,
            energy_minimization_device=args.energy_minimization_device,
            energy_minimization_cutoff=args.energy_minimization_cutoff,
            energy_minimization_tolerance=args.energy_minimization_tolerance,
            energy_minimization_max_iterations=args.energy_minimization_max_iterations,
            energy_minimization_log_interval=args.energy_minimization_log_interval,
            energy_minimization_ignore_existing=args.energy_minimization_ignore_existing,
            skip_sampling=args.skip_sampling,
            skip_add_hydrogen=args.skip_add_hydrogen,
            skip_fix_structure=args.skip_fix_structure,
            skip_fix_structure_clashes=args.skip_fix_structure_clashes,
            custom_model_checkpoint_path=args.custom_model_checkpoint_path,
            custom_model_num_timesteps=args.custom_model_num_timesteps,
            custom_model_num_layers=args.custom_model_num_layers,
            custom_model_dim_hidden=args.custom_model_dim_hidden,
            custom_model_cutoff=args.custom_model_cutoff,
        )
        app.backmap_file(args.INPUT, args.output)
    except (CGBackError, Exception) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        if args.debug:
            traceback.print_exc(file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
