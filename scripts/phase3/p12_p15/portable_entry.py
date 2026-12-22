"""Path guard for the authenticated P12-P15 stage runner.

This adapter did not produce the historical results. It rejects clinical or
patient-level work roots inside the public source checkout, then delegates to
the exact authenticated stage module.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PUBLIC_ROOT = Path(__file__).resolve().parents[3]
STAGES = ("feasibility", "parity", "maps", "score", "p12", "p13", "p14", "p15", "report")


def validate_private_roots(research_root: Path, downloads_root: Path) -> tuple[Path, Path]:
    public = PUBLIC_ROOT.resolve()
    research = research_root.expanduser().resolve(strict=True)
    downloads = downloads_root.expanduser().resolve(strict=True)
    for name, candidate in (("research", research), ("downloads", downloads)):
        if candidate == public or candidate.is_relative_to(public):
            raise ValueError(f"{name.upper()}_ROOT_INSIDE_PUBLIC_REPOSITORY")
    return research, downloads


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--downloads-root", type=Path, required=True)
    args = parser.parse_args(argv)
    research, downloads = validate_private_roots(args.research_root, args.downloads_root)

    import stages

    previous = sys.argv
    try:
        sys.argv = [str(Path(stages.__file__)), args.stage, "--repo", str(research), "--downloads", str(downloads)]
        stages.main()
    finally:
        sys.argv = previous


if __name__ == "__main__":
    main()
