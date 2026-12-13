"""Verify SHA-256 of distributed files against manifest.json.

Checks:
  1. Every file listed in manifest.json['file_sha256'] exists and its
     SHA-256 matches the recorded value.
  2. manifest.json['public_release_record_sha256'] matches the actual
     SHA-256 of PUBLIC_RELEASE_RECORD.json.
  3. Every regular file under the package root is either listed in the
     manifest, equal to one of the two separately tracked files
     (manifest.json, PUBLIC_RELEASE_RECORD.json), or inside one of the
     excluded transient directories (.git, .venv, __pycache__,
     .pytest_cache, reproduced). Any other file triggers an error.
  4. No file listed in the manifest is missing from disk.

Exit code 0 on success, 1 on any failure. Each failure is printed on
its own line.
"""
from pathlib import Path
import hashlib
import json
import sys

EXCLUDED_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "reproduced"}

ROOT = Path(__file__).resolve().parent.parent


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_excluded(rel: Path) -> bool:
    return any(part in EXCLUDED_DIRS for part in rel.parts)


def main() -> int:
    manifest_path = ROOT / "manifest.json"
    record_path = ROOT / "PUBLIC_RELEASE_RECORD.json"
    if not manifest_path.exists():
        print("FAIL: manifest.json not found", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text())
    expected = manifest.get("file_sha256", {})
    expected_record_sha = manifest.get("public_release_record_sha256")

    errors: list[str] = []
    passed = 0

    # (1) every listed file matches
    for rel, exp_hash in sorted(expected.items()):
        p = ROOT / rel
        if not p.exists():
            errors.append(f"MISSING: {rel} is in manifest but not on disk")
            continue
        actual = sha256_of(p)
        if actual != exp_hash:
            errors.append(
                f"HASH MISMATCH: {rel}\n    expected: {exp_hash}\n    actual:   {actual}"
            )
        else:
            passed += 1

    # (2) PUBLIC_RELEASE_RECORD.json hash matches
    if expected_record_sha is None:
        errors.append(
            "NO RECORD HASH: manifest.json does not carry public_release_record_sha256"
        )
    elif not record_path.exists():
        errors.append("MISSING: PUBLIC_RELEASE_RECORD.json not found")
    else:
        actual_record_sha = sha256_of(record_path)
        if actual_record_sha != expected_record_sha:
            errors.append(
                "HASH MISMATCH: PUBLIC_RELEASE_RECORD.json\n"
                f"    expected: {expected_record_sha}\n"
                f"    actual:   {actual_record_sha}"
            )
        else:
            passed += 1

    # (3) no stray distributed files
    tracked = set(expected.keys()) | {"manifest.json", "PUBLIC_RELEASE_RECORD.json"}
    extra: list[str] = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if is_excluded(rel):
            continue
        rel_str = rel.as_posix()
        if rel_str not in tracked:
            extra.append(rel_str)
    for rel_str in extra:
        errors.append(f"EXTRA: {rel_str} is under the package root but not tracked")

    # Report
    if errors:
        for e in errors:
            print(f"  {e}", file=sys.stderr)
        print(
            f"\nFAIL: {len(errors)} issue(s); {passed} check(s) passed",
            file=sys.stderr,
        )
        return 1
    print(f"Verified {len(expected)} files + PUBLIC_RELEASE_RECORD.json; no extras")
    return 0


if __name__ == "__main__":
    sys.exit(main())
