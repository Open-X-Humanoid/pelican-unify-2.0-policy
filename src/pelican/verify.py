"""Verify a release against the digest catalogue shipped with the code."""

import argparse
import json
from pathlib import Path

from .checkpoint import sha, verify


def verify_release(folder: str | Path) -> int:
    """Check the files in one release directory and return the number verified."""
    folder = Path(folder)
    catalog = json.loads(Path(__file__).with_name("release.json").read_text())
    if folder.name not in catalog:
        raise ValueError(f"Expected one of {', '.join(catalog)} or use --local for a trained model")
    files = catalog[folder.name]
    for name, expected in files.items():
        if sha(folder / name) != expected:
            raise ValueError(f"Checksum mismatch for {name}")
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="Release directories to verify")
    parser.add_argument(
        "--local", action="store_true", help="Use a locally trained model's own checksums"
    )
    args = parser.parse_args()
    for folder in args.paths:
        try:
            if args.local:
                print(f"{folder.name} verified {verify(folder)} tensors")
            else:
                print(f"{folder.name} verified {verify_release(folder)} files")
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"{folder}: {exc}")


if __name__ == "__main__":
    main()
