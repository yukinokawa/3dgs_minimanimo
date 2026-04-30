from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from .config import ExperimentConfig
from .dataset import SceneValidationReport


def load_metrics(model_path: str | Path) -> dict[str, Any]:
    results_path = Path(model_path) / "results.json"
    if not results_path.exists():
        return {}
    with results_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_summary(
    config: ExperimentConfig,
    dataset_report: SceneValidationReport,
    repo_commit: str,
    commands: list[list[str]],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "repo_commit": repo_commit,
        "config": config.to_dict(),
        "dataset_report": dataset_report.to_dict(),
        "commands": commands,
        "metrics": metrics,
    }


def write_summary_json(path: str | Path, summary: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


def write_summary_markdown(path: str | Path, summary: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    dataset_report = summary["dataset_report"]
    metrics = summary["metrics"]

    lines = [
        "# Hybrid 3DGS Experiment Summary",
        "",
        f"- repo_commit: `{summary['repo_commit']}`",
        f"- dataset_valid: `{dataset_report['is_valid']}`",
        f"- image_count: `{dataset_report['image_count']}`",
        f"- model_path: `{summary['config']['model_path']}`",
        "",
        "## Custom Training Changes",
        "",
        f"- densify_schedule: `{summary['config']['train']['densify_schedule']}`",
        f"- densify_grad_threshold: `{summary['config']['train']['densify_grad_threshold']}`",
        f"- densify_grad_threshold_final: `{summary['config']['train']['densify_grad_threshold_final']}`",
        f"- opacity_reg: `{summary['config']['train']['opacity_reg']}`",
        f"- scale_reg: `{summary['config']['train']['scale_reg']}`",
        "",
        "## Metrics",
        "",
    ]

    if metrics:
        lines.append("```json")
        lines.append(json.dumps(metrics, indent=2))
        lines.append("```")
    else:
        lines.append("Metrics were not generated yet.")

    lines.extend(
        [
            "",
            "## Commands",
            "",
            "```text",
            *[" ".join(command) for command in summary["commands"]],
            "```",
        ]
    )

    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
