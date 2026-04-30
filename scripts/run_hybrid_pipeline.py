from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hybrid3dgs.config import load_config
from hybrid3dgs.dataset import format_validation_report, validate_colmap_scene
from hybrid3dgs.runner import Official3DGSRunner


def main() -> None:
    parser = ArgumentParser(description="Run a hybrid 3DGS experiment on top of the official codebase.")
    parser.add_argument("--config", required=True, help="Path to the JSON experiment config.")
    parser.add_argument(
        "--stage",
        choices=("validate", "train", "render", "metrics", "all"),
        default="all",
        help="Which part of the pipeline to run.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.stage == "validate":
        report = validate_colmap_scene(config.dataset_path, images_subdir=config.images_subdir)
        print(format_validation_report(report))
        raise SystemExit(0 if report.is_valid else 1)

    runner = Official3DGSRunner(config)
    summary = runner.run(stage=args.stage, dry_run=args.dry_run)
    print(f"Summary written to: {config.model_path}/experiment_summary.md")
    print(f"Repo commit: {summary['repo_commit']}")


if __name__ == "__main__":
    main()
