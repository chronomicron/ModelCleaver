"""Recognizes and lists local model-weight artifacts in user-selected or conventional
folders. Uses filesystem metadata and filename heuristics only: it does not download,
open, convert, or modify model contents.
Entry points: `common_model_paths()` and `scan_model_paths()`; used by the Models page and profile migration.
Version history: see Git history for this file."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import re


MODEL_SUFFIXES = {".gguf", ".safetensors", ".bin", ".pt", ".pth", ".onnx"}
SKIP_DIRECTORY_NAMES = {
    ".git",
    ".venv",
    "venv",
    "site-packages",
    "__pycache__",
    "node_modules",
    "blobs",
    "refs",
    "logs",
    "GLCache",
}
RESOURCE_FILE_PREFIXES = (
    "tokenizer",
    "sentencepiece",
    "nfkc",
    "vocab",
    "merges",
    "ggml-vocab",
)
WEIGHT_FILE_PREFIXES = ("pytorch_model", "model", "consolidated", "weights", "checkpoint")


@dataclass(frozen=True)
class ModelArtifact:
    name: str
    format: str
    size_bytes: int
    path: str
    model_name: str = ""
    family_name: str = ""
    quantization: str = ""
    parameter_count: str = ""
    source: str = ""
    revision: str = ""


_QUANT_SUFFIX = re.compile(
    r"(?:[-_.](?:IQ\d+_[A-Za-z0-9]+|Q\d+(?:_K)?(?:_[A-Za-z0-9]+)?|F(?:16|32)|BF16|FP16|FP32))$",
    re.IGNORECASE,
)
_PARAMETER_SUFFIX = re.compile(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?[bB](?![A-Za-z0-9])")


def common_model_paths() -> list[Path]:
    home = Path.home()
    hf_home = Path(os.environ.get("HF_HOME", home / ".cache" / "huggingface"))
    candidates = [
        Path(os.environ["HF_HUB_CACHE"]) if os.environ.get("HF_HUB_CACHE") else hf_home / "hub",
        home / ".cache" / "huggingface" / "hub",
        home / "models",
        home / "Models",
        home / ".cache" / "lm-studio" / "models",
        home / ".lmstudio" / "models",
        home / ".unsloth",
    ]
    found: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        if path.is_dir():
            resolved = str(path.resolve())
            if resolved not in seen:
                found.append(path)
                seen.add(resolved)
    return found


def model_name_for_path(path: str | Path) -> str:
    """Infer a readable model label from Hugging Face or ordinary model folders."""
    path = Path(path)
    for parent in path.parents:
        if parent.name.startswith("models--"):
            return parent.name.removeprefix("models--").replace("--", "/")
    for parent in path.parents:
        if any((parent / marker).is_file() for marker in ("config.json", "model_index.json")):
            if parent.name == "snapshots":
                continue
            return parent.name
    stem = re.sub(r"-mmproj(?:[-_].*)?$", "", path.stem, flags=re.I)
    if re.match(r"^(model|pytorch_model|consolidated|weights|checkpoint)([-_.]|$)", stem, re.I):
        parent = path.parent
        if parent.name in {"models", "hub", "snapshots", "checkpoints", "weights"}:
            parent = parent.parent
        return parent.name
    return stem


def _artifact_metadata(path: Path, model_name: str) -> dict[str, str]:
    """Infer only filename/cache facts; never open large weight artifacts."""
    stem = path.stem
    quantization = ""
    match = _QUANT_SUFFIX.search(stem)
    if match:
        quantization = match.group(0).lstrip("-_.").upper()
    parameter_match = _PARAMETER_SUFFIX.search(stem)
    parameter_count = parameter_match.group(0) if parameter_match else ""

    family = model_name
    if match:
        family = stem[:match.start()].rstrip("-_.") or model_name
        family = re.sub(r"[-_.](?:requant(?:ized)?|quant(?:ized)?|original|candidate|experiment)$", "", family, flags=re.I).rstrip("-_.") or model_name

    source = ""
    revision = ""
    for parent in path.parents:
        if parent.name.startswith("models--"):
            source = "Hugging Face cache · " + parent.name.removeprefix("models--").replace("--", "/")
            parts = path.parts
            for index, part in enumerate(parts[:-1]):
                if part == "snapshots" and index + 1 < len(parts):
                    revision = parts[index + 1]
                    break
            break
    return {
        "family_name": family,
        "quantization": quantization,
        "parameter_count": parameter_count,
        "source": source,
        "revision": revision,
    }


def _is_model_weight(path: Path, suffix: str | None = None) -> bool:
    suffix = (suffix or path.suffix).lower()
    name = path.name.lower()
    if name.startswith(RESOURCE_FILE_PREFIXES):
        return False
    if suffix in {".gguf", ".safetensors"}:
        return True
    if suffix in {".bin", ".pt", ".pth", ".onnx"}:
        recognized_name = name.startswith(WEIGHT_FILE_PREFIXES)
        has_model_config = any(
            (parent / marker).is_file()
            for parent in (path.parent, path.parent.parent)
            for marker in ("config.json", "model_index.json")
        )
        return recognized_name or has_model_config
    return False


def scan_model_paths(paths: list[str | Path]) -> list[ModelArtifact]:
    artifacts: list[ModelArtifact] = []
    seen_files: set[str] = set()
    for root in paths:
        root_path = Path(root).expanduser()
        if not root_path.is_dir():
            continue
        for current, dirnames, filenames in os.walk(root_path, followlinks=False):
            dirnames[:] = [
                name
                for name in dirnames
                if name not in SKIP_DIRECTORY_NAMES and not name.endswith((".venv", "-venv"))
            ]
            for filename in filenames:
                path = Path(current) / filename
                suffix = path.suffix.lower()
                if path.is_symlink():
                    # Some launchers expose a suffixless alias for a weight file.
                    # Prefer a recognized target suffix, while retaining the link's
                    # suffix when the target is an opaque blob (for example a cache).
                    try:
                        target_suffix = path.resolve(strict=True).suffix.lower()
                    except OSError:
                        target_suffix = ""
                    if target_suffix in MODEL_SUFFIXES:
                        suffix = target_suffix
                if suffix not in MODEL_SUFFIXES or not _is_model_weight(path, suffix):
                    continue
                try:
                    resolved = str(path.resolve())
                    if resolved in seen_files or not path.is_file():
                        continue
                    seen_files.add(resolved)
                    size_bytes = path.stat().st_size
                except OSError:
                    continue
                artifacts.append(
                    ModelArtifact(
                        path.stem,
                        suffix.lstrip("."),
                        size_bytes,
                        str(path),
                        model_name_for_path(path),
                        **_artifact_metadata(path, model_name_for_path(path)),
                    )
                )
    return sorted(artifacts, key=lambda item: (item.name.casefold(), item.path.casefold()))
