"""Reject evaluator output paths that alias their inputs.

The standalone benchmark CLIs call :func:`validate_output_destinations` after
resolving their config and input paths but before opening raw streams or writing
atomic checkpoints. Canonical paths catch symlink/relative aliases; device and
inode identity also catches existing hard links on filesystems that support it.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Iterable


NamedPath = tuple[str, str | Path | None]


def _canonical(label: str, value: str | Path) -> tuple[Path, tuple[int, int] | None]:
    path = Path(value).expanduser()
    try:
        canonical = path.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"cannot safely resolve {label} path {path}: {exc}") from exc
    try:
        file_stat = path.stat()
    except FileNotFoundError:
        return canonical, None
    except OSError as exc:
        raise ValueError(f"cannot safely resolve {label} path {path}: {exc}") from exc
    identity = (file_stat.st_dev, file_stat.st_ino) if stat.S_ISREG(file_stat.st_mode) else None
    return canonical, identity


def validate_output_destinations(
    outputs: Iterable[NamedPath], inputs: Iterable[NamedPath],
) -> None:
    """Fail before writes if any output aliases an input or another output.

    A missing output path is allowed. Existing regular files are also compared
    by device/inode so a destination hard-linked to an input is protected.
    The caller may still intentionally replace its own prior result/checkpoint,
    provided that file is not also one of the current invocation's inputs.
    """
    normalized_outputs = [
        (label, *_canonical(label, path)) for label, path in outputs if path is not None
    ]
    normalized_inputs = [
        (label, *_canonical(label, path)) for label, path in inputs if path is not None
    ]

    for index, (label, destination, file_id) in enumerate(normalized_outputs):
        for input_label, input_path, input_id in normalized_inputs:
            if destination == input_path or (file_id is not None and file_id == input_id):
                raise ValueError(
                    f"unsafe output path collision: {label} destination {destination} "
                    f"aliases input {input_label} ({input_path}); choose a different output path"
                )
        for other_label, other_path, other_id in normalized_outputs[index + 1:]:
            if destination == other_path or (file_id is not None and file_id == other_id):
                raise ValueError(
                    f"unsafe output path collision: {label} destination {destination} "
                    f"aliases output {other_label} ({other_path})"
                )
