"""Dataset registry and safe, idempotent acquisition utilities for RSI-Enzyme.

The acquisition layer deliberately does not guess download URLs. Each remote
artifact must be declared in a dataset manifest with a verified source URL.
Existing local datasets are reused; downloads and extraction are atomic where
possible and never silently overwrite an existing artifact.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import json
import os
import shutil
import tarfile
import tempfile
import zipfile


class DatasetError(RuntimeError):
    """Base exception for dataset acquisition and validation failures."""


class DatasetConfigurationError(DatasetError):
    """Raised when a dataset manifest is incomplete or invalid."""


class DatasetIntegrityError(DatasetError):
    """Raised when a downloaded or extracted artifact fails validation."""


@dataclass(frozen=True)
class ArtifactSpec:
    """One source file or archive required by a dataset.

    `expected_files` are paths relative to `extract_to` for archives, or paths
    relative to the dataset root for non-archive files. A SHA-256 checksum is
    optional only when the publisher does not provide one; the manager still
    records the checksum of every downloaded file in its acquisition report.
    """

    name: str
    filename: str
    url: str | None = None
    sha256: str | None = None
    archive_type: str = "none"  # none | zip | tar | tar.gz | tgz
    extract_to: str | None = None
    expected_files: tuple[str, ...] = ()
    required: bool = True

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ArtifactSpec":
        data = dict(value)
        data["expected_files"] = tuple(data.get("expected_files", ()))
        return cls(**data)


@dataclass(frozen=True)
class DatasetSpec:
    """Dataset-level acquisition and provenance configuration."""

    dataset_id: str
    display_name: str
    root_dir: Path
    artifacts: tuple[ArtifactSpec, ...] = field(default_factory=tuple)
    description: str = ""
    version: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class DatasetRegistry:
    """Load and resolve dataset specifications from a JSON manifest."""

    def __init__(self, specs: Iterable[DatasetSpec]):
        specs = tuple(specs)
        self._specs = {spec.dataset_id: spec for spec in specs}
        if len(self._specs) != len(specs):
            raise DatasetConfigurationError("Dataset IDs must be unique.")

    @classmethod
    def from_json(cls, manifest_path: str | Path, base_dir: str | Path | None = None):
        manifest_path = Path(manifest_path).expanduser().resolve()
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        root = Path(base_dir).expanduser().resolve() if base_dir else manifest_path.parent
        specs = []
        for item in payload.get("datasets", []):
            dataset_root = Path(item.get("root_dir", item["dataset_id"]))
            if not dataset_root.is_absolute():
                dataset_root = root / dataset_root
            specs.append(DatasetSpec(
                dataset_id=item["dataset_id"],
                display_name=item.get("display_name", item["dataset_id"]),
                root_dir=dataset_root,
                artifacts=tuple(ArtifactSpec.from_dict(a) for a in item.get("artifacts", [])),
                description=item.get("description", ""),
                version=item.get("version"),
                metadata=item.get("metadata", {}),
            ))
        return cls(specs)

    def get(self, dataset_id: str) -> DatasetSpec:
        try:
            return self._specs[dataset_id]
        except KeyError as exc:
            raise DatasetConfigurationError(
                f"Unknown dataset '{dataset_id}'. Available: {sorted(self._specs)}"
            ) from exc

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs))


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_member_path(root: Path, member_name: str) -> Path:
    """Resolve an archive member and reject absolute paths / traversal."""
    pure = PurePosixPath(member_name)
    if pure.is_absolute() or ".." in pure.parts:
        raise DatasetIntegrityError(f"Unsafe archive member path: {member_name!r}")
    target = (root / Path(*pure.parts)).resolve()
    if root.resolve() not in target.parents and target != root.resolve():
        raise DatasetIntegrityError(f"Archive member escapes extraction root: {member_name!r}")
    return target


def _extract_archive(archive_path: Path, destination: Path, archive_type: str) -> None:
    if destination.exists():
        raise DatasetIntegrityError(
            f"Extraction destination already exists; refusing to overwrite: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.extract-", dir=destination.parent))
    try:
        kind = archive_type.lower()
        if kind == "zip":
            with zipfile.ZipFile(archive_path) as archive:
                for info in archive.infolist():
                    target = _safe_member_path(staging, info.filename)
                    if info.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(info) as src, target.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
        elif kind in {"tar", "tar.gz", "tgz"}:
            mode = "r:gz" if kind in {"tar.gz", "tgz"} else "r:"
            with tarfile.open(archive_path, mode) as archive:
                for member in archive.getmembers():
                    target = _safe_member_path(staging, member.name)
                    if member.issym() or member.islnk() or member.isdev():
                        raise DatasetIntegrityError(
                            f"Links and device entries are not allowed in dataset archives: {member.name}"
                        )
                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                    elif member.isfile():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        source = archive.extractfile(member)
                        if source is None:
                            raise DatasetIntegrityError(f"Could not read archive member: {member.name}")
                        with source, target.open("wb") as dst:
                            shutil.copyfileobj(source, dst)
        else:
            raise DatasetConfigurationError(f"Unsupported archive_type: {archive_type}")
        staging.replace(destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _download(url: str, destination: Path, timeout: int = 60) -> str:
    """Stream a URL to a temporary file, then atomically publish it."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise DatasetIntegrityError(f"Refusing to overwrite existing download: {destination}")
    temporary = destination.with_name(destination.name + ".part")
    if temporary.exists():
        temporary.unlink()
    request = Request(url, headers={"User-Agent": "RSI-Enzyme-dataset-manager/1.0"})
    digest = sha256()
    try:
        with urlopen(request, timeout=timeout) as response, temporary.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
        if temporary.stat().st_size == 0:
            raise DatasetIntegrityError(f"Downloaded file is empty: {url}")
        temporary.replace(destination)
        return digest.hexdigest()
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        temporary.unlink(missing_ok=True)
        raise DatasetError(f"Download failed for {url}: {exc}") from exc
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _artifact_expected_paths(spec: ArtifactSpec, root: Path) -> list[Path]:
    if spec.archive_type == "none":
        return [root / item for item in spec.expected_files] or [root / spec.filename]
    extract_root = root / (spec.extract_to or Path(spec.filename).stem)
    return [extract_root / item for item in spec.expected_files]


def ensure_dataset(spec: DatasetSpec, *, timeout: int = 60) -> dict[str, Any]:
    """Ensure all required artifacts exist; download/extract only when absent.

    A present archive is reused. If expected extracted files are absent, the
    archive is extracted only when its extraction directory does not already
    exist. Existing incomplete extraction directories are reported, not
    overwritten, so the user can inspect or remove them deliberately.
    """
    root = Path(spec.root_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "dataset_id": spec.dataset_id,
        "display_name": spec.display_name,
        "root_dir": str(root),
        "version": spec.version,
        "artifacts": [],
        "ready": True,
    }

    for artifact in spec.artifacts:
        local_file = root / artifact.filename
        item_report: dict[str, Any] = {
            "name": artifact.name,
            "file": str(local_file),
            "downloaded": False,
            "extracted": False,
            "expected_files": [],
        }
        expected = _artifact_expected_paths(artifact, root)
        item_report["expected_files"] = [str(p) for p in expected]
        expected_present = bool(expected) and all(p.is_file() for p in expected)

        if artifact.archive_type == "none" and expected_present:
            actual_hash = sha256_file(expected[0])
            if artifact.sha256 and actual_hash.lower() != artifact.sha256.lower():
                raise DatasetIntegrityError(
                    f"Checksum mismatch for existing file {expected[0]}: {actual_hash}"
                )
            item_report.update(status="already_available", sha256=actual_hash)
            report["artifacts"].append(item_report)
            continue

        if artifact.archive_type != "none" and expected_present:
            archive_hash = sha256_file(local_file) if local_file.is_file() else None
            if artifact.sha256 and archive_hash and archive_hash.lower() != artifact.sha256.lower():
                raise DatasetIntegrityError(f"Checksum mismatch for archive {local_file}")
            item_report.update(status="already_available", sha256=archive_hash)
            report["artifacts"].append(item_report)
            continue

        if not local_file.exists():
            if not artifact.url:
                if artifact.required:
                    raise DatasetConfigurationError(
                        f"Dataset '{spec.dataset_id}' is missing '{artifact.name}' and no download URL is configured."
                    )
                item_report["status"] = "optional_missing"
                report["artifacts"].append(item_report)
                continue
            actual_hash = _download(artifact.url, local_file, timeout=timeout)
            item_report["downloaded"] = True
            item_report["sha256"] = actual_hash
        else:
            actual_hash = sha256_file(local_file)
            item_report["sha256"] = actual_hash

        if artifact.sha256 and actual_hash.lower() != artifact.sha256.lower():
            local_file.unlink(missing_ok=True)
            raise DatasetIntegrityError(
                f"SHA-256 mismatch for {local_file}: expected {artifact.sha256}, got {actual_hash}"
            )

        if artifact.archive_type != "none":
            destination = root / (artifact.extract_to or Path(artifact.filename).stem)
            if not destination.exists():
                _extract_archive(local_file, destination, artifact.archive_type)
                item_report["extracted"] = True
            missing = [str(path) for path in expected if not path.is_file()]
            if missing:
                raise DatasetIntegrityError(
                    f"Archive '{artifact.filename}' did not provide expected files: {missing}"
                )
        elif not expected_present and not expected[0].is_file():
            raise DatasetIntegrityError(f"Expected dataset file is missing: {expected[0]}")

        item_report["status"] = "downloaded_and_verified" if item_report["downloaded"] else "verified_existing_archive"
        report["artifacts"].append(item_report)

    report["ready"] = all(
        item.get("status") not in {"optional_missing"} for item in report["artifacts"]
    )
    report_path = root / "acquisition_manifest.json"
    report_path.write_text(json.dumps({
        "dataset_id": spec.dataset_id,
        "display_name": spec.display_name,
        "version": spec.version,
        "description": spec.description,
        "metadata": spec.metadata,
        "artifacts": report["artifacts"],
    }, indent=2), encoding="utf-8")
    report["manifest_path"] = str(report_path)
    return report


def ensure_dataset_from_manifest(
    manifest_path: str | Path,
    dataset_id: str,
    *,
    base_dir: str | Path | None = None,
    timeout: int = 60,
) -> dict[str, Any]:
    registry = DatasetRegistry.from_json(manifest_path, base_dir=base_dir)
    return ensure_dataset(registry.get(dataset_id), timeout=timeout)
