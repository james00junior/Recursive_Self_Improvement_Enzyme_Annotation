"""User-provided dataset ingestion for RSI-Enzyme.

Supported formats
-----------------
- CSV / TSV: sequence column plus optional EC annotation column.
- JSON / JSONL: records containing sequence and optional EC annotation fields.
- FASTA: sequence-only input for prediction.

The module deliberately does not depend on PyTorch or Transformers. It converts
all supported inputs to the model's canonical record schema:
    {"primary": "M...", "ec_numbers": ["1.1.1.1", ...]}

Example
-------
from rsi_dataset_io import load_dataset

bundle = load_dataset(
    "my_proteins.csv",
    sequence_column="protein_sequence",
    annotation_column="EC",
)
print(bundle.summary)
records = bundle.records
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import csv
import json
import re

import pandas as pd


# Same four-component complete/partial EC syntax used by the RSI model.
EC_PATTERN = re.compile(r"^(\d+|-)\.(\d+|-)\.(\d+|-)\.(\d+|-)$")
EC_SPLITTER = re.compile(r"[;,|]")

SEQUENCE_ALIASES = (
    "primary",
    "sequence",
    "sequences",
    "protein_sequence",
    "amino_acid_sequence",
    "aa_sequence",
)
ANNOTATION_ALIASES = (
    "ec_numbers",
    "ec",
    "ec_number",
    "ec number",
    "enzyme_commission",
    "labels",
)
IDENTIFIER_ALIASES = ("id", "entry", "accession", "protein_id", "name")

# Standard amino acids plus commonly encountered ambiguous/rare residues.
VALID_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWYBZXJUO")


class DatasetIngestionError(ValueError):
    """Raised when an input dataset cannot be safely converted."""


@dataclass
class DatasetBundle:
    """Canonical dataset records and ingestion diagnostics."""

    records: list[dict[str, Any]]
    source_path: str
    source_format: str
    task_type: str
    summary: dict[str, Any]
    warnings: list[str]

    @property
    def has_annotations(self) -> bool:
        return self.task_type == "labelled"


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def normalize_sequence(value: Any, row_number: int) -> str:
    """Normalize whitespace/case and validate the amino-acid alphabet."""
    if _is_missing(value):
        raise DatasetIngestionError(f"Missing protein sequence at row {row_number}.")
    sequence = re.sub(r"\s+", "", str(value)).upper()
    if not sequence:
        raise DatasetIngestionError(f"Empty protein sequence at row {row_number}.")
    invalid = sorted(set(sequence) - VALID_AMINO_ACIDS)
    if invalid:
        raise DatasetIngestionError(
            f"Invalid residue character(s) at row {row_number}: {invalid}. "
            "Expected amino-acid letters (including B, X, Z, J, U and O)."
        )
    return sequence


def normalize_ec_annotations(value: Any, row_number: int) -> list[str]:
    """Parse a list, JSON-array string, or delimited EC annotation string."""
    if _is_missing(value):
        return []

    if isinstance(value, (list, tuple, set)):
        values = list(value)
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        if raw.startswith("["):
            try:
                decoded = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise DatasetIngestionError(
                    f"Malformed JSON EC list at row {row_number}: {raw!r}"
                ) from exc
            if not isinstance(decoded, list):
                raise DatasetIngestionError(
                    f"EC annotation at row {row_number} must be a JSON list."
                )
            values = decoded
        else:
            values = EC_SPLITTER.split(raw)
    else:
        raise DatasetIngestionError(
            f"Unsupported EC annotation type at row {row_number}: "
            f"{type(value).__name__}."
        )

    normalized = set()
    for item in values:
        if _is_missing(item):
            continue
        ec = str(item).strip()
        ec = re.sub(r"^EC\s*:\s*", "", ec, flags=re.IGNORECASE).strip()
        if not ec:
            continue
        if not EC_PATTERN.fullmatch(ec):
            raise DatasetIngestionError(
                f"Invalid EC annotation {ec!r} at row {row_number}. "
                "Expected four components, e.g. '1.1.1.1' or partial '1.1.-.-'."
            )
        normalized.add(ec)
    return sorted(normalized)


def _resolve_column(
    columns: list[str],
    requested: str | None,
    aliases: tuple[str, ...],
    role: str,
    required: bool,
) -> str | None:
    if requested is not None:
        if requested not in columns:
            raise DatasetIngestionError(
                f"Configured {role} column {requested!r} was not found. "
                f"Available columns: {columns}"
            )
        return requested

    by_lower = {str(column).strip().lower(): column for column in columns}
    matches = [by_lower[name] for name in aliases if name in by_lower]
    # Deduplicate in case aliases resolve to the same original column.
    matches = list(dict.fromkeys(matches))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise DatasetIngestionError(
            f"More than one possible {role} column was found: {matches}. "
            f"Pass {role}_column explicitly."
        )
    if required:
        raise DatasetIngestionError(
            f"Could not identify a {role} column. Available columns: {columns}. "
            f"Pass {role}_column explicitly."
        )
    return None


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".tsv", ".tab"}:
        return pd.read_csv(path, sep="\t")
    raise DatasetIngestionError(f"Unsupported table extension: {path.suffix}")


def _read_json_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        raise DatasetIngestionError(f"Dataset file is empty: {path}")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        # JSON Lines: one JSON object per non-empty line.
        try:
            payload = [json.loads(line) for line in text.splitlines() if line.strip()]
        except json.JSONDecodeError as exc:
            raise DatasetIngestionError(
                f"File is neither valid JSON nor valid JSON Lines: {path.name}"
            ) from exc

    if isinstance(payload, dict):
        wrappers = [key for key in ("data", "records", "examples") if key in payload]
        if len(wrappers) != 1 or not isinstance(payload[wrappers[0]], list):
            raise DatasetIngestionError(
                "JSON object must contain exactly one list wrapper: "
                "'data', 'records', or 'examples'."
            )
        payload = payload[wrappers[0]]

    if not isinstance(payload, list) or not payload:
        raise DatasetIngestionError("JSON dataset must be a non-empty list of records.")
    if not all(isinstance(item, dict) for item in payload):
        raise DatasetIngestionError("Every JSON dataset item must be an object.")
    return payload


def _read_fasta(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    current_id: str | None = None
    chunks: list[str] = []

    def flush() -> None:
        if current_id is None:
            return
        if not chunks:
            raise DatasetIngestionError(f"FASTA record {current_id!r} has no sequence.")
        records.append({
            "id": current_id,
            "primary": "".join(chunks),
        })

    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                header = line[1:].strip()
                if not header:
                    raise DatasetIngestionError(
                        f"FASTA header is empty at line {line_number}."
                    )
                current_id = header.split()[0]
                chunks = []
            else:
                if current_id is None:
                    raise DatasetIngestionError(
                        f"FASTA sequence appears before the first header at line {line_number}."
                    )
                chunks.append(line)
    flush()

    if not records:
        raise DatasetIngestionError("No FASTA records were found.")
    return records


def _records_from_frame(
    frame: pd.DataFrame,
    sequence_column: str | None,
    annotation_column: str | None,
    identifier_column: str | None,
) -> tuple[list[dict[str, Any]], bool]:
    columns = frame.columns.tolist()
    seq_col = _resolve_column(
        columns, sequence_column, SEQUENCE_ALIASES, "sequence", required=True
    )
    ann_col = _resolve_column(
        columns, annotation_column, ANNOTATION_ALIASES, "annotation", required=False
    )
    id_col = _resolve_column(
        columns, identifier_column, IDENTIFIER_ALIASES, "identifier", required=False
    )
    records = []
    for position, (_, row) in enumerate(frame.iterrows(), start=1):
        sequence = normalize_sequence(row[seq_col], position)
        annotations = (
            normalize_ec_annotations(row[ann_col], position) if ann_col else []
        )
        item = {"primary": sequence, "ec_numbers": annotations}
        if id_col and not _is_missing(row[id_col]):
            item["id"] = str(row[id_col]).strip()
        records.append(item)
    return records, ann_col is not None


def _records_from_json(
    payload: list[dict[str, Any]],
    sequence_column: str | None,
    annotation_column: str | None,
    identifier_column: str | None,
) -> tuple[list[dict[str, Any]], bool]:
    columns = list(dict.fromkeys(key for item in payload for key in item))
    seq_col = _resolve_column(
        columns, sequence_column, SEQUENCE_ALIASES, "sequence", required=True
    )
    ann_col = _resolve_column(
        columns, annotation_column, ANNOTATION_ALIASES, "annotation", required=False
    )
    id_col = _resolve_column(
        columns, identifier_column, IDENTIFIER_ALIASES, "identifier", required=False
    )
    records = []
    for position, item in enumerate(payload, start=1):
        if seq_col not in item:
            raise DatasetIngestionError(
                f"JSON record {position} is missing sequence field {seq_col!r}."
            )
        sequence = normalize_sequence(item[seq_col], position)
        annotations = []
        if ann_col and ann_col in item:
            annotations = normalize_ec_annotations(item[ann_col], position)
        record = {"primary": sequence, "ec_numbers": annotations}
        if id_col and id_col in item and not _is_missing(item[id_col]):
            record["id"] = str(item[id_col]).strip()
        records.append(record)
    return records, ann_col is not None


def load_dataset(
    path: str | Path,
    *,
    sequence_column: str | None = None,
    annotation_column: str | None = None,
    identifier_column: str | None = None,
    require_annotations: bool = False,
    reject_duplicate_sequences: bool = False,
) -> DatasetBundle:
    """Load a user dataset and convert it to canonical RSI-Enzyme records.

    Column names may be supplied explicitly. If omitted, only a small set of
    unambiguous common names is recognized. Missing annotations are allowed
    for prediction datasets unless ``require_annotations=True``.

    Duplicate sequences are reported as a warning by default. Set
    ``reject_duplicate_sequences=True`` to reject them.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Dataset file not found: {source}")
    suffix = source.suffix.lower()

    if suffix in {".csv", ".tsv", ".tab"}:
        frame = _read_table(source)
        records, annotation_field_present = _records_from_frame(
            frame, sequence_column, annotation_column, identifier_column
        )
        source_format = "tsv" if suffix in {".tsv", ".tab"} else "csv"
    elif suffix in {".json", ".jsonl", ".ndjson"}:
        payload = _read_json_records(source)
        records, annotation_field_present = _records_from_json(
            payload, sequence_column, annotation_column, identifier_column
        )
        source_format = "jsonl" if suffix in {".jsonl", ".ndjson"} else "json"
    elif suffix in {".fa", ".fasta", ".faa"}:
        if sequence_column or annotation_column or identifier_column:
            raise DatasetIngestionError(
                "Column mappings are not applicable to FASTA input."
            )
        records = _read_fasta(source)
        records = [
            {
                "primary": normalize_sequence(item["primary"], index),
                "ec_numbers": [],
                "id": item["id"],
            }
            for index, item in enumerate(records, start=1)
        ]
        annotation_field_present = False
        source_format = "fasta"
    else:
        raise DatasetIngestionError(
            f"Unsupported file type {suffix!r}. Supported: CSV, TSV, JSON, JSONL, FASTA."
        )

    if not records:
        raise DatasetIngestionError("The dataset contains no protein records.")

    if require_annotations and not annotation_field_present:
        raise DatasetIngestionError(
            "This workflow requires EC annotations, but no annotation column was found."
        )

    if annotation_field_present:
        empty_rows = [
            index for index, record in enumerate(records, start=1)
            if not record["ec_numbers"]
        ]
        if empty_rows:
            preview = empty_rows[:10]
            raise DatasetIngestionError(
                f"EC annotations are missing or empty for {len(empty_rows)} records "
                f"(first row numbers: {preview}). Use sequence-only prediction mode "
                "or supply annotations for every training/evaluation record."
            )

    sequence_counts: dict[str, int] = {}
    for record in records:
        sequence_counts[record["primary"]] = sequence_counts.get(record["primary"], 0) + 1
    duplicate_sequences = sum(count - 1 for count in sequence_counts.values() if count > 1)
    if duplicate_sequences and reject_duplicate_sequences:
        raise DatasetIngestionError(
            f"Found {duplicate_sequences} duplicate sequence record(s)."
        )

    label_counts: dict[str, int] = {}
    partial_label_count = 0
    for record in records:
        for ec in record["ec_numbers"]:
            label_counts[ec] = label_counts.get(ec, 0) + 1
            if "-" in ec:
                partial_label_count += 1

    task_type = "labelled" if annotation_field_present else "prediction"
    warnings = []
    if duplicate_sequences:
        warnings.append(
            f"{duplicate_sequences} duplicate sequence record(s) were found; "
            "they were retained."
        )
    if partial_label_count:
        warnings.append(
            f"{partial_label_count} partial EC annotation assignment(s) were found. "
            "The model's existing partial-label masking policy should be retained."
        )

    summary = {
        "records": len(records),
        "unique_sequences": len(sequence_counts),
        "duplicate_sequence_records": duplicate_sequences,
        "annotated_records": sum(bool(record["ec_numbers"]) for record in records),
        "unique_ec_labels": len(label_counts),
        "complete_ec_labels": sum("-" not in label for label in label_counts),
        "partial_ec_labels": sum("-" in label for label in label_counts),
        "mean_sequence_length": round(
            sum(len(record["primary"]) for record in records) / len(records), 2
        ),
        "max_sequence_length": max(len(record["primary"]) for record in records),
        "task_type": task_type,
    }

    return DatasetBundle(
        records=records,
        source_path=str(source.resolve()),
        source_format=source_format,
        task_type=task_type,
        summary=summary,
        warnings=warnings,
    )
