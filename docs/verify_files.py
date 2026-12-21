"""Verify the distributed inputs and reference outputs. No external packages."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "docs" / "checksums.sha256"


def main():
    seen = set()
    errors = []
    for entry in MANIFEST.read_text(encoding="utf-8").splitlines():
        expected, name = entry.split("  ", 1)
        path = (ROOT / name).resolve()
        if ROOT not in path.parents or name in seen:
            raise ValueError(f"Invalid or duplicate path: {name}")
        seen.add(name)
        if not path.is_file():
            errors.append(f"Missing: {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(f"Changed: {name}")
    if errors or not seen:
        raise SystemExit("\n".join(errors) or "Empty manifest")
    print(f"Verified {len(seen)} data files, model artifacts, tables and figures.")


if __name__ == "__main__":
    main()
