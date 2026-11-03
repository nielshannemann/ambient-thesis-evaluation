import hashlib
import importlib.util
import io
import tarfile
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "restore_ranking_archive", Path(__file__).resolve().parents[1] / "scripts/restore_ranking_archive.py"
)
recovery = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(recovery)


def make_archive(tmp_path, files):
    path = tmp_path / "originals.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for name, content in files:
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_restore_only_missing_examples_and_preserve_summary(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    summary = root / "results/llama8b-n100/summary.jsonl"
    summary.parent.mkdir(parents=True)
    summary.write_bytes(b"local summary\r\n")
    archive, sha = make_archive(tmp_path, [
        ("results/llama8b-n100/summary.jsonl", b"different summary\n"),
        ("results/llama8b-n100/example_dirs/1/y0.jsonl", b'{"log_odds": 1}\n'),
    ])
    assert recovery.restore(archive, root, sha) == (1, 0)
    assert recovery.restore(archive, root, sha, check_only=True) == (0, 1)
    assert summary.read_bytes() == b"local summary\r\n"


def test_conflict_preflight_prevents_partial_restore(tmp_path):
    root = tmp_path / "repo"
    conflict = root / "results/llama8b-n100/example_dirs/1/d.jsonl"
    conflict.parent.mkdir(parents=True)
    conflict.write_bytes(b"do not replace")
    archive, sha = make_archive(tmp_path, [
        ("results/llama8b-n100/example_dirs/1/y0.jsonl", b"new file"),
        ("results/llama8b-n100/example_dirs/1/d.jsonl", b"conflict"),
    ])
    with pytest.raises(ValueError, match="Conflicting"):
        recovery.restore(archive, root, sha)
    assert not conflict.with_name("y0.jsonl").exists()
    assert conflict.read_bytes() == b"do not replace"


@pytest.mark.parametrize("name", [
    "../escape", "/results/llama8b-n100/file", "results/other-run/file",
    "results/llama8b-n100/../escape", "results/llama8b-n100/C:/file",
    "results\\llama8b-n100\\file",
])
def test_reject_unsafe_members(name):
    with pytest.raises(ValueError, match="Unsafe"):
        recovery.validate_members([tarfile.TarInfo(name)])


def test_reject_duplicate_paths_and_links():
    member = tarfile.TarInfo("results/llama8b-n100/example_dirs/1/y0.jsonl")
    with pytest.raises(ValueError, match="Duplicate"):
        recovery.validate_members([member, member])
    member.type = tarfile.SYMTYPE
    with pytest.raises(ValueError, match="Unsafe"):
        recovery.validate_members([member])


def test_bad_hash_or_missing_files_fail_without_writes(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    archive, sha = make_archive(tmp_path, [
        ("results/llama8b-n100/example_dirs/1/d.jsonl", b"original"),
    ])
    with pytest.raises(ValueError, match="SHA-256"):
        recovery.restore(archive, root, "0" * 64)
    with pytest.raises(ValueError, match="original files are missing"):
        recovery.restore(archive, root, sha, check_only=True)
    assert not (root / "results").exists()
