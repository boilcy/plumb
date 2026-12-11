"""Filesystem metadata and Git LFS pointer extractor."""

from __future__ import annotations

from dataclasses import dataclass

from plumb.core.engine import extractor
from plumb.core.types import FileEntry, Inventory

LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1\n"
_LFS_POINTER_MAX_BYTES = 1024
_LFS_POINTER_PEEK_BYTES = 256


@dataclass(frozen=True, slots=True)
class FileStatFact:
    """Per-file size, suffix, and Git LFS pointer status."""

    rel_path: str
    size: int
    suffix: str
    is_lfs_pointer: bool


def _is_lfs_pointer(entry: FileEntry) -> bool:
    if entry.size < len(LFS_POINTER_HEADER) or entry.size > _LFS_POINTER_MAX_BYTES:
        return False
    try:
        with entry.abs_path.open("rb") as fh:
            head = fh.read(_LFS_POINTER_PEEK_BYTES)
    except OSError:
        return False
    return head.replace(b"\r\n", b"\n").startswith(LFS_POINTER_HEADER)


@extractor("fs.stat", version="1")
def FS_STAT_EXTRACTOR(entry: FileEntry, _inventory: Inventory) -> FileStatFact:
    """Extract basic stat metadata and Git LFS pointer status for one file."""
    return FileStatFact(
        rel_path=entry.rel_path,
        size=entry.size,
        suffix=entry.suffix,
        is_lfs_pointer=_is_lfs_pointer(entry),
    )
