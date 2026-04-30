from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path


PATCHES = (
    ("submodules/simple-knn/simple_knn.cu", "#include <float.h>"),
    (
        "submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu",
        "#include <cstdint>",
    ),
    (
        "submodules/diff-gaussian-rasterization/cuda_rasterizer/backward.cu",
        "#include <cstdint>",
    ),
)


def ensure_header(path: Path, header_line: str) -> bool:
    if not path.exists():
        print(f"[skip] missing: {path}")
        return False

    text = path.read_text(encoding="utf-8")
    if header_line in text:
        print(f"[ok] already patched: {path.name} <- {header_line}")
        return False

    lines = text.splitlines()
    insert_at = 0
    while insert_at < len(lines) and lines[insert_at].startswith("#include"):
        insert_at += 1

    lines.insert(insert_at, header_line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[patch] {path} <- {header_line}")
    return True


def main() -> None:
    parser = ArgumentParser(description="Apply small build patches to the official Gaussian Splatting repo.")
    parser.add_argument(
        "--repo-dir",
        default="third_party/gaussian-splatting",
        help="Path to the official gaussian-splatting repository.",
    )
    args = parser.parse_args()

    repo_dir = Path(args.repo_dir).resolve()
    if not repo_dir.exists():
        raise FileNotFoundError(f"Repository not found: {repo_dir}")

    changed = 0
    for relative_path, header_line in PATCHES:
        changed += int(ensure_header(repo_dir / relative_path, header_line))

    print(f"Patched files: {changed}")


if __name__ == "__main__":
    main()
