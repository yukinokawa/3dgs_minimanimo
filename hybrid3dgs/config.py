from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class TrainConfig:
    iterations: int = 7000
    test_iterations: list[int] = field(default_factory=lambda: [7000])
    save_iterations: list[int] = field(default_factory=lambda: [7000])
    checkpoint_iterations: list[int] = field(default_factory=list)
    densify_from_iter: int = 500
    densify_until_iter: int = 7000
    densification_interval: int = 100
    densify_grad_threshold: float = 0.0005
    densify_grad_threshold_final: float = 0.0002
    densify_schedule: str = "linear"
    opacity_reg: float = 0.0
    scale_reg: float = 0.0
    eval_mode: bool = True
    random_background: bool = False
    white_background: bool = False
    optimizer_type: str = "default"
    disable_viewer: bool = True
    quiet: bool = False


@dataclass
class ExperimentConfig:
    repo_dir: str = "third_party/gaussian-splatting"
    dataset_path: str = ""
    images_subdir: str = "images"
    depths_subdir: str = ""
    model_path: str = "outputs/default_run"
    render_train: bool = False
    render_test: bool = True
    run_metrics: bool = True
    python_executable: str = "python3"
    train: TrainConfig = field(default_factory=TrainConfig)

    def validate(self) -> None:
        if not self.dataset_path:
            raise ValueError("dataset_path is required")
        if not self.model_path:
            raise ValueError("model_path is required")

        schedule = self.train.densify_schedule
        if schedule not in {"constant", "linear", "cosine"}:
            raise ValueError(
                f"Unsupported densify_schedule '{schedule}'. Use constant, linear, or cosine."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    raw = _load_json(config_path)
    train_raw = raw.pop("train", {})

    train = TrainConfig(**train_raw)
    config = ExperimentConfig(train=train, **raw)
    config.validate()
    return config
