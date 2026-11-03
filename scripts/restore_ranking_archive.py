"""Verify and restore the separately distributed original ranking pools.

Only missing example_dirs files are written. Summaries and experiment code
are never replaced. No model inference or score calculation is performed.
"""

import argparse
import hashlib
import shutil
import tarfile
from pathlib import Path, PurePosixPath


ARCHIVE_SHA256 = "f82480f88ff972683506a31ba4b4364b5ac516004e11b6edfe5fb97215d44280"
RUN_NAMES = {f"llada8b-n10-d{t}" for t in (2, 4, 8, 16, 32, 64, 128)} | {
    "llama8b-n100", "llama8b-n100-t2.0",
}


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate_members(members: list[tarfile.TarInfo]) -> None:
    seen = set()
    for member in members:
        path = PurePosixPath(member.name)
        if (
            path.is_absolute() or ".." in path.parts or "\\" in member.name
            or any(":" in part for part in path.parts)
            or len(path.parts) < 2 or path.parts[0] != "results"
            or path.parts[1] not in RUN_NAMES
            or not (member.isfile() or member.isdir())
        ):
            raise ValueError(f"Unsafe or unexpected archive member: {member.name}")
        key = path.as_posix().casefold()
        if key in seen:
            raise ValueError(f"Duplicate archive member: {member.name}")
        seen.add(key)


def safe_destination(root: Path, name: str) -> Path:
    target = root.joinpath(*PurePosixPath(name).parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Destination escapes repository: {name}")
    for part in (target, *target.parents):
        if part == root:
            break
        if part.is_symlink():
            raise ValueError(f"Symbolic link in destination: {part}")
    return target


def restore(archive_path: Path, root: Path, expected_hash: str, check_only: bool = False) -> tuple[int, int]:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError("Repository root must exist")
    if file_hash(archive_path) != expected_hash:
        raise ValueError("Archive SHA-256 does not match the recorded original")
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        validate_members(members)
        plan = []
        existing = 0
        # Complete the conflict check before writing any destination files.
        for member in members:
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or len(parts) < 4 or parts[2] != "example_dirs":
                continue
            destination = safe_destination(root, member.name)
            with archive.extractfile(member) as source:
                sha = hashlib.file_digest(source, "sha256").hexdigest()
            if destination.exists():
                if not destination.is_file() or file_hash(destination) != sha:
                    raise ValueError(f"Conflicting existing file; nothing replaced: {destination}")
                existing += 1
            else:
                plan.append((member, destination, sha))
        if check_only and plan:
            raise ValueError(f"{len(plan)} original files are missing; run without --check to restore them")
        for member, destination, sha in plan:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, destination.open("xb") as output:
                shutil.copyfileobj(source, output)
            if file_hash(destination) != sha:
                raise ValueError(f"Post-copy checksum mismatch: {destination}")
    return len(plan), existing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--check", action="store_true", help="Verify restored files without writing")
    args = parser.parse_args()
    try:
        copied, existing = restore(args.archive, args.repo_root, ARCHIVE_SHA256, args.check)
    except (ValueError, OSError, tarfile.TarError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Archive verified; restored {copied} files; {existing} existing files verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
