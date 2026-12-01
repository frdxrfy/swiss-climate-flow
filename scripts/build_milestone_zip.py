"""Build a clean Gradescope submission zip excluding .venv, .env, .git, data/, and outputs/."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

EXCLUDE_TOP_DIRS = {
    ".venv",
    ".git",
    ".pytest_cache",
    ".ruff_cache",
    "data",
    "checkpoints",
    "outputs",
}
EXCLUDE_NAMES = {".env", ".DS_Store"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean repo zip for Gradescope Milestone 1.")
    parser.add_argument("--out", type=Path, default=Path("swiss-climate-flow-milestone1.zip"))
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_path = args.out if args.out.is_absolute() else root / args.out

    count = 0
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            if rel.parts[0] in EXCLUDE_TOP_DIRS:
                continue
            if any(part == "__pycache__" for part in rel.parts):
                continue
            if path.name in EXCLUDE_NAMES or path.suffix == ".zip":
                continue
            zf.write(path, arcname=Path(root.name) / rel)
            count += 1

    print(f"Wrote {count} files to {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
