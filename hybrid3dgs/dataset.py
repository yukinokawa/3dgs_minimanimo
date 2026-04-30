from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


@dataclass
class SceneValidationReport:
    scene_root: str
    images_dir: str
    sparse_zero_dir: str
    has_scene_root: bool
    has_images_dir: bool
    has_sparse_zero_dir: bool
    has_camera_model: bool
    has_image_model: bool
    has_points_model: bool
    image_count: int
    is_valid: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _exists_any(directory: Path, names: tuple[str, ...]) -> bool:
    return any((directory / name).exists() for name in names)


def validate_colmap_scene(scene_root: str | Path, images_subdir: str = "images") -> SceneValidationReport:
    root = Path(scene_root)
    images_dir = root / images_subdir
    sparse_zero_dir = root / "sparse" / "0"

    has_scene_root = root.exists()
    has_images_dir = images_dir.exists()
    has_sparse_zero_dir = sparse_zero_dir.exists()

    has_camera_model = has_sparse_zero_dir and _exists_any(sparse_zero_dir, ("cameras.bin", "cameras.txt"))
    has_image_model = has_sparse_zero_dir and _exists_any(sparse_zero_dir, ("images.bin", "images.txt"))
    has_points_model = has_sparse_zero_dir and _exists_any(sparse_zero_dir, ("points3D.bin", "points3D.txt", "points3D.ply"))

    image_count = 0
    if has_images_dir:
        image_count = sum(1 for path in images_dir.iterdir() if path.suffix in IMAGE_SUFFIXES)

    is_valid = all(
        (
            has_scene_root,
            has_images_dir,
            has_sparse_zero_dir,
            has_camera_model,
            has_image_model,
            has_points_model,
            image_count > 0,
        )
    )

    return SceneValidationReport(
        scene_root=str(root),
        images_dir=str(images_dir),
        sparse_zero_dir=str(sparse_zero_dir),
        has_scene_root=has_scene_root,
        has_images_dir=has_images_dir,
        has_sparse_zero_dir=has_sparse_zero_dir,
        has_camera_model=has_camera_model,
        has_image_model=has_image_model,
        has_points_model=has_points_model,
        image_count=image_count,
        is_valid=is_valid,
    )


def format_validation_report(report: SceneValidationReport) -> str:
    lines = [
        f"scene_root: {report.scene_root}",
        f"images_dir: {report.images_dir}",
        f"sparse_zero_dir: {report.sparse_zero_dir}",
        f"has_scene_root: {report.has_scene_root}",
        f"has_images_dir: {report.has_images_dir}",
        f"has_sparse_zero_dir: {report.has_sparse_zero_dir}",
        f"has_camera_model: {report.has_camera_model}",
        f"has_image_model: {report.has_image_model}",
        f"has_points_model: {report.has_points_model}",
        f"image_count: {report.image_count}",
        f"is_valid: {report.is_valid}",
    ]
    return "\n".join(lines)
