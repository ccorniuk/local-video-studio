"""Post-approval cleanup utility: clears temporary working scratch while preserving final deliverables."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

from local_video_studio.config import StudioConfig, resolve_slug_dir


@dataclass
class CleanupSummary:
    """Result of a cleanup run."""

    target: Path
    removed: bool
    dry_run: bool
    freed_mb: float
    preserved_deliverables: list[tuple[str, float]] = field(default_factory=list)
    failed_removals: list[str] = field(default_factory=list)
    remaining_mb: float = 0.0


def _rmtree_checked(target: Path) -> tuple[list[str], float]:
    """Remove a directory tree without silently ignoring errors."""
    errors: list[str] = []

    def _record(path_obj: object, exc: BaseException) -> None:
        errors.append(f"{path_obj}: {exc}")

    if sys.version_info >= (3, 12):
        shutil.rmtree(target, onexc=lambda _fn, p, e: _record(p, e))
    else:
        shutil.rmtree(target, onerror=lambda _fn, p, ei: _record(p, ei[1]))

    remaining = dir_size_mb(target) if target.exists() else 0.0
    return errors, remaining


def dir_size_mb(path: Path) -> float:
    """Calculate total recursive size of a directory in megabytes."""
    if not path.exists():
        return 0.0
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            try:
                total += os.path.getsize(os.path.join(root, fname))
            except OSError:
                pass
    return total / (1024 * 1024)


def clean_project(
    *,
    slug: str | None = None,
    all_scratch: bool = False,
    dry_run: bool = False,
    config: StudioConfig,
) -> CleanupSummary:
    """Delete temporary scratch files for one slug or all scratch projects."""
    if all_scratch:
        target = config.work_dir
        mb = dir_size_mb(target)
        removed = False
        errors: list[str] = []
        remaining = 0.0
        if target.exists():
            if not dry_run:
                errors, remaining = _rmtree_checked(target)
                target.mkdir(parents=True, exist_ok=True)
                removed = len(errors) == 0 or remaining < mb
            else:
                removed = True
        return CleanupSummary(
            target=target,
            removed=removed,
            dry_run=dry_run,
            freed_mb=round(max(0.0, mb - remaining), 2),
            failed_removals=errors,
            remaining_mb=round(remaining, 2),
        )

    if not slug:
        raise ValueError("Provide a project `--slug` or pass `--all-scratch`.")

    work = resolve_slug_dir(config.work_dir, slug)
    mb = dir_size_mb(work)
    removed = False
    errors = []
    remaining = 0.0
    if work.exists():
        if not dry_run:
            errors, remaining = _rmtree_checked(work)
            removed = not work.exists() or remaining < mb
        else:
            removed = True

    preserved: list[tuple[str, float]] = []
    deliv = resolve_slug_dir(config.deliverables_dir, slug)
    if deliv.is_dir():
        for entry in sorted(deliv.iterdir()):
            if entry.is_file():
                preserved.append((entry.name, round(entry.stat().st_size / (1024 * 1024), 2)))

    return CleanupSummary(
        target=work,
        removed=removed,
        dry_run=dry_run,
        freed_mb=round(max(0.0, mb - remaining), 2),
        preserved_deliverables=preserved,
        failed_removals=errors,
        remaining_mb=round(remaining, 2),
    )
