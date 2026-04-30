from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import subprocess
from typing import Sequence

from .config import ExperimentConfig
from .dataset import validate_colmap_scene
from .report import build_summary, load_metrics, write_summary_json, write_summary_markdown


class Official3DGSRunner:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.repo_dir = Path(config.repo_dir).resolve()
        self.model_path = Path(config.model_path).resolve()

    def repo_commit(self) -> str:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=self.repo_dir,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    def build_train_command(self) -> list[str]:
        cfg = self.config
        train = cfg.train
        command = [
            cfg.python_executable,
            "train.py",
            "-s",
            cfg.dataset_path,
            "-i",
            cfg.images_subdir,
            "-m",
            cfg.model_path,
            "--iterations",
            str(train.iterations),
            "--densify_from_iter",
            str(train.densify_from_iter),
            "--densify_until_iter",
            str(train.densify_until_iter),
            "--densification_interval",
            str(train.densification_interval),
            "--densify_grad_threshold",
            str(train.densify_grad_threshold),
            "--densify_grad_threshold_final",
            str(train.densify_grad_threshold_final),
            "--densify_schedule",
            train.densify_schedule,
            "--opacity_reg",
            str(train.opacity_reg),
            "--scale_reg",
            str(train.scale_reg),
            "--optimizer_type",
            train.optimizer_type,
        ]
        if cfg.depths_subdir:
            command.extend(["--depths", cfg.depths_subdir])
        if train.eval_mode:
            command.append("--eval")
        if train.random_background:
            command.append("--random_background")
        if train.white_background:
            command.append("--white_background")
        if train.disable_viewer:
            command.append("--disable_viewer")
        if train.quiet:
            command.append("--quiet")
        if train.test_iterations:
            command.extend(["--test_iterations", *[str(item) for item in train.test_iterations]])
        if train.save_iterations:
            command.extend(["--save_iterations", *[str(item) for item in train.save_iterations]])
        if train.checkpoint_iterations:
            command.extend(
                ["--checkpoint_iterations", *[str(item) for item in train.checkpoint_iterations]]
            )
        return command

    def build_render_command(self) -> list[str]:
        cfg = self.config
        command = [
            cfg.python_executable,
            "render.py",
            "-m",
            cfg.model_path,
            "-s",
            cfg.dataset_path,
            "-i",
            cfg.images_subdir,
        ]
        if cfg.depths_subdir:
            command.extend(["--depths", cfg.depths_subdir])
        if cfg.train.eval_mode:
            command.append("--eval")
        if not cfg.render_train:
            command.append("--skip_train")
        if not cfg.render_test:
            command.append("--skip_test")
        if cfg.train.quiet:
            command.append("--quiet")
        return command

    def build_metrics_command(self) -> list[str]:
        return [self.config.python_executable, "metrics.py", "-m", self.config.model_path]

    def run_command(self, command: Sequence[str], dry_run: bool = False) -> None:
        print("$ " + " ".join(command))
        if dry_run:
            return
        subprocess.run(list(command), cwd=self.repo_dir, check=True)

    def run(self, stage: str = "all", dry_run: bool = False) -> dict[str, object]:
        dataset_report = validate_colmap_scene(
            self.config.dataset_path,
            images_subdir=self.config.images_subdir,
        )
        if not dataset_report.is_valid:
            raise RuntimeError("Dataset validation failed. Check experiment_summary.md for details.")

        self.model_path.mkdir(parents=True, exist_ok=True)
        commands: list[list[str]] = []

        if stage in {"train", "all"}:
            train_command = self.build_train_command()
            commands.append(train_command)
            self.run_command(train_command, dry_run=dry_run)

        if stage in {"render", "all"}:
            render_command = self.build_render_command()
            commands.append(render_command)
            self.run_command(render_command, dry_run=dry_run)

        if stage in {"metrics", "all"} and self.config.run_metrics:
            metrics_command = self.build_metrics_command()
            commands.append(metrics_command)
            self.run_command(metrics_command, dry_run=dry_run)

        repo_commit = self.repo_commit()
        metrics = {} if dry_run else load_metrics(self.model_path)
        summary = build_summary(
            config=self.config,
            dataset_report=dataset_report,
            repo_commit=repo_commit,
            commands=commands,
            metrics=metrics,
        )
        write_summary_json(self.model_path / "experiment_summary.json", summary)
        write_summary_markdown(self.model_path / "experiment_summary.md", summary)
        return summary
