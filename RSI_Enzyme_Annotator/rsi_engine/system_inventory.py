
"""Read-only inventory of the RSI-Enzyme project.

This module discovers project files and records metadata about source files,
datasets, model artefacts, and experiment reports.

It does not import the training application, load model checkpoints,
execute pipeline stages, or modify project files.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _default_project_root() -> Path:
    """Return the directory containing the existing project modules."""
    return Path(__file__).resolve().parent.parent


def _file_metadata(path: Path, hash_file: bool = False) -> dict[str, Any]:
    """Return filesystem metadata without loading model artefacts."""
    try:
        stat = path.stat()

        result = {
            "path": str(path),
            "name": path.name,
            "size_bytes": stat.st_size,
            "modified_time": stat.st_mtime,
            "is_file": path.is_file(),
        }

        if hash_file and path.is_file():
            digest = hashlib.sha256()

            with path.open("rb") as stream:
                for chunk in iter(
                    lambda: stream.read(1024 * 1024), b""
                ):
                    digest.update(chunk)

            result["sha256"] = digest.hexdigest()

        return result

    except OSError as exc:
        return {
            "path": str(path),
            "name": path.name,
            "error": str(exc),
        }


def _directory_entries(path: Path) -> dict[str, Any]:
    """Summarise one directory without recursively scanning it."""
    if not path.exists():
        return {
            "path": str(path),
            "exists": False,
            "files": [],
            "directories": [],
        }

    if not path.is_dir():
        return {
            "path": str(path),
            "exists": False,
            "error": "Path is not a directory",
        }

    files = []
    directories = []
    errors = []

    try:
        for child in sorted(
            path.iterdir(),
            key=lambda item: item.name.lower(),
        ):
            if child.is_file():
                files.append(_file_metadata(child))

            elif child.is_dir():
                directories.append(child.name)

    except OSError as exc:
        errors.append(str(exc))

    return {
        "path": str(path),
        "exists": True,
        "files": files,
        "directories": directories,
        "errors": errors,
    }


def _read_json_metadata(path: Path) -> dict[str, Any]:
    """Read a JSON metadata file without retaining its full contents."""
    result = _file_metadata(path)

    if "error" in result:
        return result

    try:
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)

        result["readable_json"] = True
        result["top_level_type"] = type(value).__name__

        if isinstance(value, dict):
            result["keys"] = sorted(
                str(key) for key in value.keys()
            )

        elif isinstance(value, list):
            result["item_count"] = len(value)

    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError,
    ) as exc:
        result["readable_json"] = False
        result["read_error"] = str(exc)

    return result


def _inspect_output_directory(path: Path) -> dict[str, Any]:
    """Inspect recognised baseline artefacts without loading weights."""
    expected = {
        "checkpoint": path / "checkpoints" / "best_model.pt",
        "labels": path / "labels.json",
        "config": path / "config.json",
        "training_history": path / "results" / "training_history.csv",
        "test_summary": path / "results" / "test_summary.json",
        "experiment_record": path / "results" / "experiment_record.json",
    }

    artefacts = {}

    for name, artefact_path in expected.items():

        if artefact_path.is_file():

            if artefact_path.suffix.lower() == ".json":
                artefacts[name] = _read_json_metadata(
                    artefact_path
                )

            else:
                artefacts[name] = _file_metadata(
                    artefact_path
                )

        else:
            artefacts[name] = {
                "path": str(artefact_path),
                "exists": False,
            }

    return {
        "name": path.name,
        "path": str(path),
        "exists": path.is_dir(),
        "artefacts": artefacts,
    }


def build_system_inventory(
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Build a read-only inventory of the RSI-Enzyme project."""
    root = (
        Path(project_root).expanduser().resolve()
        if project_root
        else _default_project_root()
    )

    if not root.exists() or not root.is_dir():
        raise NotADirectoryError(
            f"Invalid project root: {root}"
        )

    source_names = (
        "rsi_pipeline_consolidated.py",
        "rsi_enzyme_ankh_cnn_multilabel.py",
        "rsi_dataset_io.py",
        "dataset_manager.py",
    )

    source_files = {}

    for name in source_names:
        path = root / name

        if path.is_file():
            source_files[name] = _file_metadata(
                path,
                hash_file=True,
            )

        else:
            source_files[name] = {
                "path": str(path),
                "exists": False,
            }

    directories = {
        name: _directory_entries(root / name)
        for name in (
            "data",
            "outputs",
            "experiments",
            "notebooks",
            "rsi_app",
        )
    }

    output_candidates = []
    outputs_path = root / "outputs"

    if outputs_path.is_dir():

        for child in sorted(
            outputs_path.iterdir(),
            key=lambda item: item.name.lower(),
        ):

            if child.is_dir():
                output_candidates.append(
                    _inspect_output_directory(child)
                )

    return {
        "inventory_version": 1,
        "project_root": str(root),
        "read_only": True,
        "source_files": source_files,
        "directories": directories,
        "output_candidates": output_candidates,
        "safety": {
            "checkpoint_weights_loaded": False,
            "training_executed": False,
            "project_files_modified": False,
            "recursive_dataset_scan_performed": False,
        },
    }


def format_inventory_summary(
    inventory: dict[str, Any],
) -> str:
    """Format the inventory as a readable summary."""
    lines = [
        "RSI-ENZYME SYSTEM INVENTORY",
        f"Project root: {inventory['project_root']}",
        "",
        "Core source files:",
    ]

    for name, metadata in inventory["source_files"].items():

        status = (
            "present"
            if "sha256" in metadata
            else "error"
            if "error" in metadata
            else "missing"
        )

        size = metadata.get("size_bytes")
        suffix = f" ({size:,} bytes)" if size is not None else ""

        lines.append(f"  - {name}: {status}{suffix}")

    lines.extend(["", "Project directories:"])

    for name, metadata in inventory["directories"].items():
        status = (
            "present" if metadata.get("exists") else "missing"
        )
        lines.append(f"  - {name}: {status}")

    lines.extend(["", "Detected output candidates:"])

    if not inventory["output_candidates"]:
        lines.append("  - None detected")

    for candidate in inventory["output_candidates"]:

        present = [
            name
            for name, item in candidate["artefacts"].items()
            if item.get("exists", "size_bytes" in item)
        ]

        lines.append(
            f"  - {candidate['name']}: "
            + (
                ", ".join(present)
                if present
                else "no recognised artefacts"
            )
        )

    lines.extend([
        "",
        "Safety: read-only inventory; checkpoint weights "
        "were not loaded.",
    ])

    return "\n".join(lines)
