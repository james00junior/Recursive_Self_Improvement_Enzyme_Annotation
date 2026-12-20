"""RSI-Enzyme end-to-end data, benchmark, model diagnostics, training, and validation pipeline.

Consolidates the former rsi_data.py and rsi_benchmarks.py modules into one
importable script. The application remains the source of truth for EC parsing,
label-vocabulary construction, and partial-annotation target/mask encoding.

Typical notebook use
--------------------
from pathlib import Path
import sys

RSI_DIR = Path.home() / "Documents/ml_hands_on_challenge/ml_biosciences_submission/RSI_Enzyme"
sys.path.insert(0, str(RSI_DIR))
import rsi_pipeline as pipeline

app = pipeline.load_application()
results = pipeline.run_pipeline(app=app)

The returned dictionary exposes every major intermediate result so the
notebook can inspect individual stages without duplicating pipeline logic.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any
import ast
import gc
import hashlib
import importlib.util
import inspect
import json
import platform
import re
import shutil
import sys
import time

import numpy as np
import pandas as pd
import psutil
import torch


# ---------------------------------------------------------------------------
# 1. Project paths and configuration
# ---------------------------------------------------------------------------

PROJECT_DIR = (
    Path.home()
    / "Documents"
    / "ml_hands_on_challenge"
    / "ml_biosciences_submission"
)
RSI_DIR = PROJECT_DIR / "RSI_Enzyme"
APP_PATH = RSI_DIR / "rsi_enzyme_ankh_cnn_multilabel.py"
DATA_DIR = (
    PROJECT_DIR
    / "protein_EC_annotation_data"
    / "data"
    / "CLEAN100"
    / "extracted"
)
OUTPUT_DIR = RSI_DIR / "data" / "processed"
TRAIN_PATH = DATA_DIR / "split30" / "split30_train_split_0.csv"
TEST_PATH = DATA_DIR / "split30" / "split30_test_split_0_curate.csv"

EC_SEPARATOR = re.compile(r"[;,|]")
PRELIMINARY_EC_PATTERN = re.compile(r"^(\d+\.\d+\.\d+)\.n\d+$", re.IGNORECASE)
STANDARD_EC_PATTERN = re.compile(
    r"^\d+\.\d+\.\d+\.(?:\d+|-|n\d*)$", re.IGNORECASE
)
COMPLETE_EC_PATTERN = re.compile(r"^\d+\.\d+\.\d+\.\d+$")


# ---------------------------------------------------------------------------
# 2. Application loading and source data
# ---------------------------------------------------------------------------

def load_application(app_path: Path = APP_PATH):
    """Import the training application directly from its source file."""
    app_path = Path(app_path)
    if not app_path.exists():
        raise FileNotFoundError(f"Application file not found: {app_path}")

    module_name = "rsi_enzyme_app_for_pipeline"
    spec = importlib.util.spec_from_file_location(module_name, app_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create an import spec for {app_path}")

    module = importlib.util.module_from_spec(spec)
    # Register before execution so dataclasses and module-level introspection work.
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    required = (
        "normalize_ec",
        "is_complete_ec",
        "build_label_vocabulary",
        "encode_annotations",
    )
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise AttributeError(f"Application is missing required functions: {missing}")
    return module


def load_source_tables(
    train_path: Path = TRAIN_PATH,
    test_path: Path = TEST_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the source split30 train and curated official-test tables."""
    train_path, test_path = Path(train_path), Path(test_path)
    if not train_path.exists():
        raise FileNotFoundError(f"Training source file not found: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Official test source file not found: {test_path}")

    train_df = pd.read_csv(train_path, sep="\t")
    test_df = pd.read_csv(test_path, sep="\t")

    required_train = {"Entry", "EC number", "Sequence"}
    required_test = {"ID", "EC", "Sequences"}
    missing_train = required_train - set(train_df.columns)
    missing_test = required_test - set(test_df.columns)
    if missing_train:
        raise ValueError(f"Training table is missing columns: {sorted(missing_train)}")
    if missing_test:
        raise ValueError(f"Test table is missing columns: {sorted(missing_test)}")
    return train_df, test_df


# ---------------------------------------------------------------------------
# 3. EC annotation audit and normalization
# ---------------------------------------------------------------------------

def split_ec_values(value: Any) -> list[str]:
    """Split an EC annotation field into individual non-empty strings."""
    if value is None or pd.isna(value):
        return []
    return [part.strip() for part in EC_SEPARATOR.split(str(value)) if part.strip()]


def normalize_preliminary_ec(ec: str) -> str:
    """Convert preliminary forms such as 2.5.1.n9 to 2.5.1.-."""
    ec = str(ec).strip()
    match = PRELIMINARY_EC_PATTERN.fullmatch(ec)
    return f"{match.group(1)}.-" if match else ec


def normalize_preliminary_annotations(value: Any) -> str:
    """Normalize preliminary EC forms, deduplicate, and return a stable string."""
    normalized = {normalize_preliminary_ec(ec) for ec in split_ec_values(value)}
    return ";".join(sorted(normalized))


def audit_ec_values(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Count raw EC forms and identify preliminary/non-standard annotations."""
    train_counts = Counter(
        ec for value in train_df["EC number"] for ec in split_ec_values(value)
    )
    test_counts = Counter(
        ec for value in test_df["EC"] for ec in split_ec_values(value)
    )
    combined = train_counts + test_counts
    preliminary = {
        ec: count for ec, count in combined.items()
        if PRELIMINARY_EC_PATTERN.fullmatch(ec)
    }
    nonstandard = {
        ec: count for ec, count in combined.items()
        if not STANDARD_EC_PATTERN.fullmatch(ec)
    }
    transformations = Counter()
    for column in (train_df["EC number"], test_df["EC"]):
        for value in column:
            for ec in split_ec_values(value):
                normalized = normalize_preliminary_ec(ec)
                if normalized != ec:
                    transformations[(ec, normalized)] += 1

    return {
        "train_raw_counts": train_counts,
        "test_raw_counts": test_counts,
        "combined_raw_counts": combined,
        "preliminary": preliminary,
        "nonstandard": nonstandard,
        "transformations": transformations,
    }


def normalize_source_tables(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep raw annotations and add normalized annotation columns."""
    train, test = train_df.copy(), test_df.copy()
    train["EC number_raw"] = train["EC number"]
    test["EC_raw"] = test["EC"]
    train["EC number_normalized"] = train["EC number_raw"].apply(
        normalize_preliminary_annotations
    )
    test["EC_normalized"] = test["EC_raw"].apply(
        normalize_preliminary_annotations
    )
    return train, test


def validate_normalized_annotations(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    app,
) -> list[dict]:
    """Validate normalized EC values using the application's parser."""
    invalid = []
    for dataset, frame, column in (
        ("train", train_df, "EC number_normalized"),
        ("test", test_df, "EC_normalized"),
    ):
        for row_index, value in frame[column].items():
            annotations = split_ec_values(value)
            try:
                app.normalize_ec(annotations)
            except (TypeError, ValueError, KeyError) as exc:
                invalid.append({
                    "dataset": dataset,
                    "row_index": int(row_index),
                    "value": value,
                    "error": str(exc),
                })
    return invalid


# ---------------------------------------------------------------------------
# 4. Record construction and label analysis
# ---------------------------------------------------------------------------

def parse_ec_annotations(value: Any) -> list[str]:
    """Parse normalized EC annotations into unique labels, preserving order."""
    return list(dict.fromkeys(split_ec_values(value)))


def build_records(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict:
    """Build model records and aligned source IDs from normalized dataframes."""
    required_train = {"Entry", "EC number_normalized", "Sequence"}
    required_test = {"ID", "EC_normalized", "Sequences"}
    if not required_train.issubset(train_df.columns):
        raise ValueError("Training table must be normalized before record creation.")
    if not required_test.issubset(test_df.columns):
        raise ValueError("Test table must be normalized before record creation.")

    def _build(frame, id_col, sequence_col, annotation_col):
        records, identifiers, skipped = [], [], 0
        for _, row in frame.iterrows():
            raw_sequence = row[sequence_col]
            sequence = "" if pd.isna(raw_sequence) else str(raw_sequence).strip()
            if not sequence:
                skipped += 1
                continue
            records.append({
                "primary": sequence,
                "ec_numbers": parse_ec_annotations(row[annotation_col]),
            })
            identifiers.append(str(row[id_col]))
        return records, identifiers, skipped

    train_records, train_ids, train_skipped = _build(
        train_df, "Entry", "Sequence", "EC number_normalized"
    )
    test_records, test_ids, test_skipped = _build(
        test_df, "ID", "Sequences", "EC_normalized"
    )
    return {
        "train_records": train_records,
        "train_ids": train_ids,
        "test_records": test_records,
        "test_ids": test_ids,
        "skipped_empty_train_sequences": train_skipped,
        "skipped_empty_test_sequences": test_skipped,
    }


def is_complete_ec(label: str) -> bool:
    """True only for four-component numeric EC labels."""
    return bool(COMPLETE_EC_PATTERN.fullmatch(str(label).strip()))


def label_counts(records: list[dict], complete_only: bool = False) -> Counter:
    """Count each distinct EC label no more than once per protein."""
    counts = Counter()
    for record in records:
        labels = set(record["ec_numbers"])
        if complete_only:
            labels = {label for label in labels if is_complete_ec(label)}
        counts.update(labels)
    return counts


def label_coverage(records: list[dict], training_labels: set[str]) -> dict:
    """Summarize known/unseen annotation assignments against training labels."""
    unseen_counts = Counter()
    affected_proteins = 0
    known_assignments = 0
    for record in records:
        labels = set(record["ec_numbers"])
        unseen = labels - training_labels
        known_assignments += len(labels & training_labels)
        if unseen:
            affected_proteins += 1
            unseen_counts.update(unseen)
    return {
        "proteins": len(records),
        "proteins_with_unseen_labels": affected_proteins,
        "unseen_assignments": sum(unseen_counts.values()),
        "distinct_unseen_labels": len(unseen_counts),
        "known_assignments": known_assignments,
        "unseen_label_counts": unseen_counts,
    }


def label_frequency_summary(
    records: list[dict],
    thresholds: tuple[int, ...] = (1, 2, 5, 10, 20, 50),
) -> dict:
    """Return label counts at support thresholds and the most frequent labels."""
    counts = label_counts(records)
    return {
        "unique_labels": len(counts),
        "threshold_counts": {
            int(t): sum(count >= t for count in counts.values()) for t in thresholds
        },
        "top_labels": counts.most_common(20),
        "support_exactly": {
            support: sum(count == support for count in counts.values())
            for support in (1, 2, 3, 4, 5)
        },
    }


def inspect_records(records: list[dict]) -> dict:
    """Calculate sequence-length, multilabel, and EC-vocabulary statistics."""
    if not records:
        raise ValueError("Cannot inspect an empty record collection.")
    lengths = [len(record["primary"]) for record in records]
    return {
        "records": len(records),
        "multi_ec_records": sum(len(record["ec_numbers"]) > 1 for record in records),
        "mean_sequence_length": round(float(np.mean(lengths)), 1),
        "median_sequence_length": int(np.median(lengths)),
        "max_sequence_length": int(max(lengths)),
        "unique_ec_labels": len(label_counts(records)),
        "unique_complete_ec_labels": len(label_counts(records, complete_only=True)),
    }


# ---------------------------------------------------------------------------
# 5. Reproducible multilabel split
# ---------------------------------------------------------------------------

def stratified_split(
    records: list[dict],
    identifiers: list[str],
    validation_size: int = 812,
    random_state: int = 42,
    expected_train_size: int | None = 7303,
    expected_valid_size: int | None = 812,
) -> dict:
    """Split all proteins using recurring complete EC labels as stratifiers.

    Singleton-label proteins remain in the population; their labels simply do
    not become stratification columns. The optional expected sizes enforce the
    known split30 partition dimensions and can be disabled with None.
    """
    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    except ImportError as exc:
        raise ImportError(
            "Install iterative-stratification: pip install iterative-stratification"
        ) from exc

    if len(records) != len(identifiers):
        raise ValueError("Record and source-ID counts differ.")
    if not records:
        raise ValueError("No records supplied for splitting.")
    if not 0 < validation_size < len(records):
        raise ValueError("validation_size must be between 1 and len(records)-1.")

    complete_counts = label_counts(records, complete_only=True)
    recurring_labels = sorted(
        label for label, count in complete_counts.items() if count >= 2
    )
    if not recurring_labels:
        raise ValueError("No recurring complete EC labels available for stratification.")

    label_to_index = {label: i for i, label in enumerate(recurring_labels)}
    y = np.zeros((len(records), len(recurring_labels)), dtype=np.int8)
    for row_index, record in enumerate(records):
        for label in set(record["ec_numbers"]):
            column = label_to_index.get(label)
            if column is not None:
                y[row_index, column] = 1

    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=validation_size / len(records),
        random_state=random_state,
    )
    train_indices, valid_indices = next(
        splitter.split(np.zeros((len(records), 1)), y)
    )

    train_records = [records[i] for i in train_indices]
    valid_records = [records[i] for i in valid_indices]
    train_ids = [identifiers[i] for i in train_indices]
    valid_ids = [identifiers[i] for i in valid_indices]

    train_sequences = {record["primary"] for record in train_records}
    valid_sequences = {record["primary"] for record in valid_records}
    overlap = train_sequences & valid_sequences
    if overlap:
        raise AssertionError(f"{len(overlap)} exact sequences occur in both partitions.")
    if expected_train_size is not None and len(train_records) != expected_train_size:
        raise AssertionError(
            f"Expected {expected_train_size} train records; got {len(train_records)}."
        )
    if expected_valid_size is not None and len(valid_records) != expected_valid_size:
        raise AssertionError(
            f"Expected {expected_valid_size} validation records; got {len(valid_records)}."
        )

    return {
        "train_records": train_records,
        "valid_records": valid_records,
        "train_ids": train_ids,
        "valid_ids": valid_ids,
        "train_indices": train_indices.tolist(),
        "valid_indices": valid_indices.tolist(),
        "recurring_labels": recurring_labels,
        "original_complete_label_counts": complete_counts,
        "sequence_overlap_count": len(overlap),
        "random_state": random_state,
        "validation_size": validation_size,
    }


def summarize_split(split: dict) -> dict:
    """Summarize partition sizes, label coverage, and sequence overlap."""
    train_records = split["train_records"]
    valid_records = split["valid_records"]
    train_counts = label_counts(train_records)
    valid_counts = label_counts(valid_records)
    train_labels, valid_labels = set(train_counts), set(valid_counts)
    return {
        "train_records": len(train_records),
        "validation_records": len(valid_records),
        "train_labels": len(train_labels),
        "validation_labels": len(valid_labels),
        "validation_labels_unseen_in_train": len(valid_labels - train_labels),
        "exact_sequence_overlap": split["sequence_overlap_count"],
        "validation_label_frequency": {
            threshold: sum(n >= threshold for n in valid_counts.values())
            for threshold in (1, 2, 5, 10)
        },
    }


# ---------------------------------------------------------------------------
# 6. Validation benchmark construction
# ---------------------------------------------------------------------------

def build_validation_benchmarks(
    valid_records: list[dict],
    label_vocab: list[str],
    app,
) -> dict:
    """Build the base annotation mask and strict (A)/broad (B) row masks.

    Benchmark A: at least one known complete EC annotation and no unseen
    complete EC annotations.

    Benchmark B: at least one known complete EC annotation. Unseen complete
    annotations are not represented in the model vocabulary; known labels are
    scored, with partial-label masking inherited from app.encode_annotations.
    """
    normalized_annotations = [
        app.normalize_ec(record["ec_numbers"]) for record in valid_records
    ]
    targets, base_mask, encoding_info = app.encode_annotations(
        normalized_annotations, label_vocab
    )
    targets = np.asarray(targets, dtype=np.float32)
    base_mask = np.asarray(base_mask, dtype=np.float32)
    if targets.shape != base_mask.shape:
        raise AssertionError("Validation targets and base mask have different shapes.")

    known_labels = set(label_vocab)
    a_rows = np.zeros(len(valid_records), dtype=bool)
    b_rows = np.zeros(len(valid_records), dtype=bool)
    unseen_per_protein = np.zeros(len(valid_records), dtype=np.int32)

    for i, annotations in enumerate(normalized_annotations):
        complete = {ec for ec in annotations if app.is_complete_ec(ec)}
        known = complete & known_labels
        unseen = complete - known_labels
        b_rows[i] = bool(known)
        a_rows[i] = bool(known) and not unseen
        unseen_per_protein[i] = len(unseen)

    a_mask, b_mask = base_mask.copy(), base_mask.copy()
    a_mask[~a_rows, :] = 0.0
    b_mask[~b_rows, :] = 0.0

    result = {
        "valid_annotations": normalized_annotations,
        "valid_targets": targets,
        "valid_base_mask": base_mask,
        "valid_info": encoding_info,
        "benchmark_a_rows": a_rows,
        "benchmark_b_rows": b_rows,
        "benchmark_a_mask": a_mask,
        "benchmark_b_mask": b_mask,
        "unseen_complete_per_protein": unseen_per_protein,
        "label_vocab": list(label_vocab),
    }
    validate_benchmarks(result)
    return result


def validate_benchmarks(benchmarks: dict) -> bool:
    """Check dimensions, finite values, benchmark nesting, and mask integrity."""
    targets = benchmarks["valid_targets"]
    base_mask = benchmarks["valid_base_mask"]
    a_rows, b_rows = benchmarks["benchmark_a_rows"], benchmarks["benchmark_b_rows"]
    a_mask, b_mask = benchmarks["benchmark_a_mask"], benchmarks["benchmark_b_mask"]

    if targets.ndim != 2:
        raise AssertionError("Validation targets must be a 2-D matrix.")
    if targets.shape != base_mask.shape or targets.shape != a_mask.shape or targets.shape != b_mask.shape:
        raise AssertionError("Target and benchmark-mask dimensions differ.")
    if not all(np.isfinite(array).all() for array in (targets, base_mask, a_mask, b_mask)):
        raise AssertionError("Targets or masks contain non-finite values.")
    if np.any(a_rows & ~b_rows):
        raise AssertionError("Benchmark A must be a subset of benchmark B.")
    if np.any(a_mask[~a_rows, :] != 0) or np.any(b_mask[~b_rows, :] != 0):
        raise AssertionError("Excluded benchmark rows have non-zero mask entries.")
    if np.any(a_mask > base_mask) or np.any(b_mask > base_mask):
        raise AssertionError("Benchmark masks cannot add evaluable entries.")
    if np.any((targets != 0) & (targets != 1)):
        raise AssertionError("Targets must be binary.")
    return True


def benchmark_summary(benchmarks: dict) -> dict:
    """Return benchmark population and evaluable-mask summary statistics."""
    a_rows = benchmarks["benchmark_a_rows"]
    b_rows = benchmarks["benchmark_b_rows"]
    return {
        "validation_proteins": int(len(a_rows)),
        "label_vocabulary_size": int(benchmarks["valid_targets"].shape[1]),
        "benchmark_a_proteins": int(a_rows.sum()),
        "benchmark_b_proteins": int(b_rows.sum()),
        "excluded_from_b": int((~b_rows).sum()),
        "benchmark_a_evaluable_entries": int(benchmarks["benchmark_a_mask"].sum()),
        "benchmark_b_evaluable_entries": int(benchmarks["benchmark_b_mask"].sum()),
        "unseen_complete_assignments": int(
            benchmarks["unseen_complete_per_protein"].sum()
        ),
        "partial_annotation_proteins": int(sum(
            any(not is_complete_ec(ec) for ec in annotations)
            for annotations in benchmarks["valid_annotations"]
        )),
    }


def save_benchmark_metadata(benchmarks: dict, path: Path) -> Path:
    """Save benchmark definitions and row eligibility for reproducibility."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "definition": {
            "A": "At least one known complete EC and no unseen complete EC annotations.",
            "B": "At least one known complete EC; score known annotations only.",
            "partial_annotations": "Use the application's encode_annotations base mask.",
        },
        "validation_proteins": len(benchmarks["benchmark_a_rows"]),
        "label_vocabulary_size": len(benchmarks["label_vocab"]),
        "benchmark_a_row_indices": np.flatnonzero(benchmarks["benchmark_a_rows"]).tolist(),
        "benchmark_b_row_indices": np.flatnonzero(benchmarks["benchmark_b_rows"]).tolist(),
        "unseen_complete_per_protein": benchmarks["unseen_complete_per_protein"].tolist(),
        "summary": benchmark_summary(benchmarks),
    }
    with path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    return path


# ---------------------------------------------------------------------------
# 7. Export and read-back verification
# ---------------------------------------------------------------------------

def export_records(records: list[dict], path: Path) -> dict:
    """Write model records as JSON in the training application's expected schema."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False)
    return {
        "path": str(path),
        "records": len(records),
        "size_mb": round(path.stat().st_size / 1024**2, 2),
    }


def export_split(
    split: dict,
    test_records: list[dict],
    test_ids: list[str],
    output_dir: Path = OUTPUT_DIR,
) -> tuple[dict, Path]:
    """Export train/validation/test JSON and source-ID split provenance."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    exports = {
        "train": export_records(split["train_records"], output_dir / "train.json"),
        "valid": export_records(split["valid_records"], output_dir / "valid.json"),
        "test": export_records(test_records, output_dir / "test.json"),
    }
    provenance = {
        "train_ids": split["train_ids"],
        "valid_ids": split["valid_ids"],
        "test_ids": test_ids,
        "train_indices": split["train_indices"],
        "valid_indices": split["valid_indices"],
        "random_state": split["random_state"],
        "validation_size": split["validation_size"],
        "stratification_label_count": len(split["recurring_labels"]),
    }
    provenance_path = output_dir / "split_provenance.json"
    with provenance_path.open("w", encoding="utf-8") as file:
        json.dump(provenance, file, indent=2)
    return exports, provenance_path


def verify_json_export(path: Path, expected_records: int) -> dict:
    """Read back a JSON export and validate count and record schema."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as file:
        loaded = json.load(file)
    if len(loaded) != expected_records:
        raise AssertionError(
            f"{path.name}: expected {expected_records} records, got {len(loaded)}."
        )
    for index, record in enumerate(loaded):
        if set(record) != {"primary", "ec_numbers"}:
            raise AssertionError(f"Unexpected schema in record {index}.")
        if not isinstance(record["primary"], str) or not isinstance(record["ec_numbers"], list):
            raise AssertionError(f"Invalid field types in record {index}.")
    return {"path": str(path), "records": len(loaded), "schema_valid": True}


# ---------------------------------------------------------------------------
# 8. End-to-end data preparation pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    app=None,
    train_path: Path = TRAIN_PATH,
    test_path: Path = TEST_PATH,
    output_dir: Path = OUTPUT_DIR,
    validation_size: int = 812,
    random_state: int = 42,
    expected_train_size: int | None = 7303,
    expected_valid_size: int | None = 812,
    save_outputs: bool = True,
    verbose: bool = True,
) -> dict:
    """Run all preparation, split, benchmark, and export stages in order.

    This function intentionally does not load Ankh or allocate model memory.
    Encoder/CNN diagnostics and training remain separate from data preparation.
    """
    app = app or load_application()

    def stage(number: int, title: str, explanation: str) -> None:
        if verbose:
            print(f"\n[{number}/8] {title}\n    {explanation}")

    stage(1, "Load source tables", "Read the original split30 training and curated official-test TSV files; verify required columns.")
    train_raw, test_raw = load_source_tables(train_path, test_path)
    audit = audit_ec_values(train_raw, test_raw)

    stage(2, "Audit and normalize EC annotations", "Count raw annotation forms, convert preliminary nN suffixes to partial EC notation, and validate with the application parser.")
    train_df, test_df = normalize_source_tables(train_raw, test_raw)
    invalid_annotations = validate_normalized_annotations(train_df, test_df, app)
    if invalid_annotations:
        raise ValueError(
            f"Found {len(invalid_annotations)} invalid normalized EC rows; "
            "inspect results['invalid_annotations'] by running stages manually."
        )

    stage(3, "Construct protein records", "Create the model-ready primary-sequence/ec_numbers schema and report missing-sequence exclusions.")
    record_data = build_records(train_df, test_df)
    train_records = record_data["train_records"]
    train_ids = record_data["train_ids"]
    test_records = record_data["test_records"]
    test_ids = record_data["test_ids"]
    train_counts = label_counts(train_records)
    test_coverage = label_coverage(test_records, set(train_counts))
    train_frequency = label_frequency_summary(train_records)

    stage(4, "Create reproducible multilabel split", "Split the original training partition into train/validation while stratifying on recurring complete EC labels; preserve singleton-label proteins.")
    split = stratified_split(
        records=train_records,
        identifiers=train_ids,
        validation_size=validation_size,
        random_state=random_state,
        expected_train_size=expected_train_size,
        expected_valid_size=expected_valid_size,
    )
    train_records_final = split["train_records"]
    valid_records = split["valid_records"]
    valid_coverage = label_coverage(valid_records, set(label_counts(train_records_final)))

    stage(5, "Build training-only EC vocabulary", "Construct the prediction label space from training annotations only to prevent validation/test leakage.")
    train_annotations = [
        app.normalize_ec(record["ec_numbers"]) for record in train_records_final
    ]
    label_vocab = app.build_label_vocabulary(train_annotations)
    if len(label_vocab) != len(set(label_vocab)):
        raise AssertionError("Model EC vocabulary contains duplicate labels.")

    stage(6, "Construct validation benchmarks A and B", "Build strict A and broad B populations; carry forward partial-annotation masks and exclude rows that are not eligible.")
    validation_benchmarks = build_validation_benchmarks(
        valid_records=valid_records,
        label_vocab=label_vocab,
        app=app,
    )
    benchmark_stats = benchmark_summary(validation_benchmarks)

    stage(7, "Export model-ready data", "Write train.json, valid.json, test.json, split provenance, and validation benchmark metadata.")
    exports, provenance_path, verification = {}, None, {}
    benchmark_metadata_path = None
    if save_outputs:
        exports, provenance_path = export_split(
            split=split,
            test_records=test_records,
            test_ids=test_ids,
            output_dir=output_dir,
        )
        output_dir = Path(output_dir)
        benchmark_metadata_path = save_benchmark_metadata(
            validation_benchmarks,
            output_dir / "validation_benchmarks.json",
        )
        verification = {
            "train": verify_json_export(
                output_dir / "train.json", len(train_records_final)
            ),
            "valid": verify_json_export(
                output_dir / "valid.json", len(valid_records)
            ),
            "test": verify_json_export(
                output_dir / "test.json", len(test_records)
            ),
        }
        if verbose:
            print("\n[8/8] Verify serialized outputs\n    Re-read each JSON export and validate record counts, keys, and field types.")
    elif verbose:
        print("\n[8/8] Export verification skipped because save_outputs=False")

    return {
        "app": app,
        "train_raw": train_raw,
        "test_raw": test_raw,
        "audit": audit,
        "train_df": train_df,
        "test_df": test_df,
        "invalid_annotations": invalid_annotations,
        "record_data": record_data,
        "train_records": train_records,
        "train_ids": train_ids,
        "test_records": test_records,
        "test_ids": test_ids,
        "train_stats": inspect_records(train_records),
        "test_stats": inspect_records(test_records),
        "train_frequency": train_frequency,
        "test_coverage": test_coverage,
        "split": split,
        "split_summary": summarize_split(split),
        "train_records_final": train_records_final,
        "valid_records": valid_records,
        "valid_coverage": valid_coverage,
        "label_vocab": label_vocab,
        "validation_benchmarks": validation_benchmarks,
        "benchmark_summary": benchmark_stats,
        "exports": exports,
        "provenance_path": provenance_path,
        "benchmark_metadata_path": benchmark_metadata_path,
        "verification": verification,
    }


def print_pipeline_summary(results: dict) -> None:
    """Print a concise report from run_pipeline()."""
    print("SOURCE DATA")
    print("  Train rows:", len(results["train_raw"]))
    print("  Official test rows:", len(results["test_raw"]))
    print("  Preliminary EC transformations:", sum(results["audit"]["transformations"].values()))
    print("  Invalid normalized annotations:", len(results["invalid_annotations"]))
    print("\nRECORDS")
    print("  Train:", results["train_stats"])
    print("  Test:", results["test_stats"])
    print("  Skipped empty sequences:", {
        "train": results["record_data"]["skipped_empty_train_sequences"],
        "test": results["record_data"]["skipped_empty_test_sequences"],
    })
    print("\nSPLIT")
    print(" ", results["split_summary"])
    print("\nLABEL COVERAGE")
    print("  Test unseen labels:", results["test_coverage"]["distinct_unseen_labels"])
    print("  Validation unseen labels:", results["valid_coverage"]["distinct_unseen_labels"])
    print("  Training vocabulary:", len(results["label_vocab"]))
    print("\nVALIDATION BENCHMARKS")
    print(" ", results["benchmark_summary"])
    if results["verification"]:
        print("\nEXPORT VERIFICATION")
        for split_name, report in results["verification"].items():
            print(f"  {split_name}: {report}")
        print("  Provenance:", results["provenance_path"])
        print("  Benchmark metadata:", results["benchmark_metadata_path"])

# ---------------------------------------------------------------------------
# 10. Environment, source-fold and application diagnostics
# ---------------------------------------------------------------------------

MODEL_NAME = "ElnaggarLab/ankh-base"  # Preserves the model used in the supplied diagnostics.
BACKUP_PATH = RSI_DIR / "rsi_enzyme_ankh_cnn_multilabel_original.py"


def get_device() -> torch.device:
    """Select the best available supported PyTorch device."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def memory_report() -> dict:
    """Return host and accelerator memory diagnostics."""
    gc.collect()
    virtual_memory = psutil.virtual_memory()
    report = {
        "available_ram_gb": round(virtual_memory.available / 1024**3, 2),
        "total_ram_gb": round(virtual_memory.total / 1024**3, 2),
        "memory_percent_used": round(virtual_memory.percent, 1),
        "device": str(get_device()),
    }
    if torch.backends.mps.is_available():
        report["mps_allocated_gb"] = round(
            torch.mps.current_allocated_memory() / 1024**3, 2
        )
        report["mps_driver_allocated_gb"] = round(
            torch.mps.driver_allocated_memory() / 1024**3, 2
        )
    if torch.cuda.is_available():
        report["cuda_allocated_gb"] = round(
            torch.cuda.memory_allocated() / 1024**3, 2
        )
    return report




def model_load_preflight(
    *,
    notebook_namespace: dict | None = None,
    min_available_ram_gb: float = 6.0,
) -> dict:
    """Assess whether loading a fresh Ankh encoder is prudent.

    The check is deliberately conservative for Apple Silicon unified memory.
    It never deletes notebook variables. Existing encoder/model references are
    reported and block a second load; a tokenizer alone is lightweight and is
    reported but does not count as a duplicate model.
    """
    namespace = notebook_namespace if notebook_namespace is not None else {}
    memory = memory_report()
    existing = {
        name: name in namespace and namespace[name] is not None
        for name in ("encoder", "model", "cnn_model")
    }
    existing_tokenizer = "tokenizer" in namespace and namespace["tokenizer"] is not None
    available = float(memory["available_ram_gb"])
    duplicate_model = any(existing.values())
    enough_memory = available >= float(min_available_ram_gb)
    safe = enough_memory and not duplicate_model

    if duplicate_model:
        reason = "A model/encoder object already exists in the notebook namespace; avoid loading a duplicate."
    elif not enough_memory:
        reason = (
            f"Only {available:.2f} GB RAM is available; the conservative threshold is "
            f"{min_available_ram_gb:.2f} GB. Free memory or restart the kernel before loading Ankh."
        )
    else:
        reason = "Memory threshold met and no existing model object was detected."

    return {
        "safe_to_load": safe,
        "reason": reason,
        "minimum_available_ram_gb": float(min_available_ram_gb),
        "memory": memory,
        "existing_model_objects": existing,
        "existing_tokenizer": existing_tokenizer,
        "recommendation": (
            "Proceed with a single diagnostic load." if safe
            else "Do not load Ankh yet. Restart/clean the notebook or wait for more RAM, then rerun this check."
        ),
    }


def _transformers_version() -> str:
    """Return the Transformers version without requiring it for data prep."""
    try:
        import transformers
        return transformers.__version__
    except ImportError:
        return "not installed (model diagnostics unavailable)"


def environment_report() -> dict:
    """Summarize software, hardware and memory configuration."""
    return {
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": _transformers_version(),
        "device": str(get_device()),
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "cuda_available": torch.cuda.is_available(),
        "ram_total_gb": round(psutil.virtual_memory().total / 1024**3, 2),
        **memory_report(),
    }


def print_environment() -> None:
    """Print environment diagnostics."""
    for key, value in environment_report().items():
        print(f"{key:24}: {value}")


def load_fold(identity: str = "split30", fold: int = 0):
    """Load one source train/test fold from the CLEAN100 extracted dataset."""
    folder = DATA_DIR / identity
    train_path = folder / f"{identity}_train_split_{fold}.csv"
    test_path = folder / f"{identity}_test_split_{fold}_curate.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Missing dataset files for {identity}, fold {fold}: "
            f"{train_path} | {test_path}"
        )
    return pd.read_csv(train_path, sep="\t"), pd.read_csv(test_path, sep="\t")


def inspect_dataset(identity: str = "split30", folds: int = 5) -> pd.DataFrame:
    """Report row counts and schemas for each requested fold."""
    rows = []
    for fold in range(folds):
        train, test = load_fold(identity, fold)
        rows.append({
            "fold": fold,
            "train_records": len(train),
            "test_records": len(test),
            "train_columns": train.columns.tolist(),
            "test_columns": test.columns.tolist(),
        })
    return pd.DataFrame(rows)


def inspect_overlap(identity: str = "split30", fold: int = 0) -> dict:
    """Check protein-ID, sequence and within-split sequence overlap."""
    train, test = load_fold(identity, fold)
    train_required = {"Entry", "Sequence"}
    test_required = {"ID", "Sequences"}
    if not train_required.issubset(train.columns):
        raise ValueError(f"Unexpected training schema: {train.columns.tolist()}")
    if not test_required.issubset(test.columns):
        raise ValueError(f"Unexpected test schema: {test.columns.tolist()}")

    train_sequences = set(train["Sequence"].dropna().astype(str))
    test_sequences = set(test["Sequences"].dropna().astype(str))
    train_ids = set(train["Entry"].dropna().astype(str))
    test_ids = set(test["ID"].dropna().astype(str))
    return {
        "shared_ids": len(train_ids & test_ids),
        "shared_sequences": len(train_sequences & test_sequences),
        "train_duplicate_sequences": int(train["Sequence"].duplicated().sum()),
        "test_duplicate_sequences": int(test["Sequences"].duplicated().sum()),
    }


def sha256_file(path: Path) -> str | None:
    """Calculate a file's SHA-256 digest; return None when it is absent."""
    path = Path(path)
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def backup_application() -> dict:
    """Create the original-source backup once; never overwrite an existing backup."""
    if not APP_PATH.exists():
        raise FileNotFoundError(APP_PATH)
    created = not BACKUP_PATH.exists()
    if created:
        shutil.copy2(APP_PATH, BACKUP_PATH)
    app_hash = sha256_file(APP_PATH)
    backup_hash = sha256_file(BACKUP_PATH)
    return {
        "backup_path": str(BACKUP_PATH),
        "created_now": created,
        "application_sha256": app_hash,
        "backup_sha256": backup_hash,
        "files_identical": app_hash == backup_hash,
    }


def inspect_application(module) -> dict:
    """Inspect the model class constructor and forward interface."""
    model_class = module.AnkhCNNForMultiLabelEC
    source = APP_PATH.read_text(encoding="utf-8")
    return {
        "model_class": model_class,
        "constructor": inspect.signature(model_class.__init__),
        "forward": inspect.signature(model_class.forward),
        "uses_t5_encoder": "T5EncoderModel.from_pretrained" in source,
    }


def verify_application_integrity(app_path: Path = APP_PATH) -> dict:
    """Verify the app's actual API and residue-pooling implementation.

    The current CNN intentionally builds its residue mask from attention_mask
    and excludes the first and last attended tokens. Special-token-mask output
    belongs to the diagnostic tokenizer path, not the application source. Do
    not require a particular variable spelling or a tokenizer option here.
    """
    source = Path(app_path).read_text(encoding="utf-8")
    required = [
        "def load_records",
        "def normalize_ec",
        "def encode_annotations",
        "class AnkhCNNForMultiLabelEC",
        "def train_one_epoch",
        "def calculate_masked_metrics",
        "def parse_args",
        "def main",
    ]
    checks = {item: item in source for item in required}
    checks["forward_accepts_attention_mask"] = bool(re.search(
        r"def forward\s*\(self,\s*input_ids[^)]*attention_mask", source, re.S
    ))
    checks["residue_mask_from_attention"] = "residue_mask = attention_mask.bool().clone()" in source
    checks["excludes_first_last_attended_tokens"] = (
        "residue_mask[i, valid_positions[0]] = False" in source
        and "residue_mask[i, valid_positions[-1]] = False" in source
    )
    checks["masked_max_pooling"] = "masked_x = x.masked_fill(~residue_mask" in source
    checks["masked_mean_pooling"] = "(x * residue_mask.to(x.dtype)).sum(dim=-1)" in source
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"Application integrity checks failed: {failed}")
    return checks


# ---------------------------------------------------------------------------
# 11. Ankh tokenizer and encoder diagnostics
# ---------------------------------------------------------------------------

def load_tokenizer(model_name: str = MODEL_NAME):
    """Load the tokenizer for the configured Ankh checkpoint."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("Install transformers to run Ankh diagnostics.") from exc
    return AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)


def load_encoder(
    model_name: str = MODEL_NAME,
    device: torch.device | None = None,
    freeze: bool = True,
):
    """Load one Ankh T5 encoder instance and optionally freeze its parameters."""
    device = device or get_device()
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    try:
        from transformers import T5EncoderModel
    except ImportError as exc:
        raise ImportError("Install transformers to run Ankh encoder diagnostics.") from exc
    encoder = T5EncoderModel.from_pretrained(
        model_name, trust_remote_code=True
    ).to(device)
    encoder.eval()
    if freeze:
        encoder.requires_grad_(False)
    return encoder


def select_test_sequences(records, sequence_key: str = "primary") -> list[str]:
    """Select shortest, approximately 400-residue, and longest sequences."""
    if isinstance(records, pd.DataFrame):
        if sequence_key not in records.columns:
            sequence_key = "Sequence"
        sequences = records[sequence_key].dropna().astype(str).tolist()
    else:
        sequences = [
            str(record[sequence_key])
            for record in records
            if record.get(sequence_key)
        ]
    if not sequences:
        raise ValueError("No valid sequences were supplied.")
    selected = [
        min(sequences, key=len),
        min(sequences, key=lambda seq: abs(len(seq) - 400)),
        max(sequences, key=len),
    ]
    return list(dict.fromkeys(selected))


def tokenize_sequences(tokenizer, sequences: list[str]):
    """Tokenize a sequence batch without truncation and retain special-token mask."""
    return tokenizer(
        sequences,
        return_tensors="pt",
        padding=True,
        truncation=False,
        add_special_tokens=True,
        return_special_tokens_mask=True,
    )


def tokenize_sequence(tokenizer, sequence: str, device=None) -> dict:
    """Tokenize one sequence and move tensor inputs to the selected device."""
    device = device or get_device()
    encoded = tokenizer(
        sequence,
        return_tensors="pt",
        truncation=False,
        add_special_tokens=True,
        return_special_tokens_mask=True,
    )
    return {key: value.to(device) for key, value in encoded.items()}


def inspect_tokenization(tokenizer, sequences: list[str], encoded) -> pd.DataFrame:
    """Summarize attended, special, residue and unknown-token counts."""
    rows = []
    for index, sequence in enumerate(sequences):
        attention = encoded["attention_mask"][index].bool()
        special = encoded["special_tokens_mask"][index].bool()
        token_ids = encoded["input_ids"][index][attention]
        special = special[attention]
        residue_ids = token_ids[~special]
        unknown_count = (
            int((residue_ids == tokenizer.unk_token_id).sum())
            if tokenizer.unk_token_id is not None else 0
        )
        rows.append({
            "sequence_length": len(sequence),
            "attended_tokens": int(len(token_ids)),
            "special_tokens": int(special.sum()),
            "residue_tokens": int(len(residue_ids)),
            "unknown_tokens": unknown_count,
        })
    return pd.DataFrame(rows)


def validate_encoder(
    encoder,
    encoded,
    device=None,
    return_hidden_states: bool = False,
) -> dict:
    """Validate encoder output/residue-mask alignment without retaining tensors by default."""
    device = device or next(encoder.parameters()).device
    inputs = {
        key: encoded[key].to(device)
        for key in ("input_ids", "attention_mask")
    }
    with torch.inference_mode():
        outputs = encoder(**inputs)
    hidden = outputs.last_hidden_state
    special = encoded["special_tokens_mask"].to(device).bool()
    attention = inputs["attention_mask"].bool()
    residue_mask = attention & ~special

    if hidden.shape[:2] != residue_mask.shape:
        raise AssertionError("Encoder output and residue mask dimensions differ.")
    residue_counts = residue_mask.sum(dim=1)
    if not torch.all(residue_counts > 0):
        raise AssertionError("At least one sequence has no residue tokens.")

    result = {
        "output_shape": tuple(hidden.shape),
        "hidden_size": int(hidden.shape[-1]),
        "residue_counts": residue_counts.detach().cpu().tolist(),
        "finite": bool(torch.isfinite(hidden).all().item()),
    }
    if return_hidden_states:
        result["hidden_states"] = hidden
        result["residue_mask"] = residue_mask
    del outputs, hidden, inputs
    return result


def test_encoder(
    encoder, tokenizer, sequences: list[str], device=None
) -> list[dict]:
    """Run isolated forward-pass diagnostics on each selected sequence."""
    device = device or get_device()
    encoder.eval()
    results = []
    for index, sequence in enumerate(sequences, start=1):
        inputs = tokenize_sequence(tokenizer, sequence, device)
        try:
            if device.type == "mps":
                torch.mps.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                outputs = encoder(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                )
            if device.type == "mps":
                torch.mps.synchronize()
            elapsed = time.perf_counter() - start
            hidden = outputs.last_hidden_state
            results.append({
                "sequence": index,
                "amino_acids": len(sequence),
                "input_tokens": int(inputs["input_ids"].shape[1]),
                "output_shape": tuple(hidden.shape),
                "hidden_size": int(hidden.shape[-1]),
                "finite": bool(torch.isfinite(hidden).all().item()),
                "forward_seconds": round(elapsed, 3),
                "status": "PASS",
            })
            del outputs, hidden
        except RuntimeError as exc:
            results.append({
                "sequence": index,
                "amino_acids": len(sequence),
                "status": "FAILED",
                "error": str(exc),
            })
            del inputs
            clear_torch_memory()
            break
        del inputs
        clear_torch_memory()
    return results


# ---------------------------------------------------------------------------
# 12. CNN interface and forward-pass diagnostics
# ---------------------------------------------------------------------------

def build_cnn_model(
    module,
    encoder,
    num_labels: int,
    device=None,
    channels: int = 256,
    dropout: float = 0.2,
):
    """Attach the supplied encoder to the application's CNN classification head."""
    device = device or get_device()
    model = module.AnkhCNNForMultiLabelEC(
        encoder=encoder,
        num_labels=num_labels,
        channels=channels,
        dropout=dropout,
    ).to(device)
    model.eval()
    return model


def test_cnn(model, tokenizer, sequences: list[str], device=None) -> list[dict]:
    """Run isolated CNN forward-pass diagnostics on selected sequences."""
    device = device or get_device()
    model.eval()
    results = []
    for index, sequence in enumerate(sequences, start=1):
        inputs = tokenize_sequence(tokenizer, sequence, device)
        try:
            if device.type == "mps":
                torch.mps.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                logits = model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                )
            if device.type == "mps":
                torch.mps.synchronize()
            elapsed = time.perf_counter() - start
            results.append({
                "sequence": index,
                "amino_acids": len(sequence),
                "input_tokens": int(inputs["input_ids"].shape[1]),
                "output_shape": tuple(logits.shape),
                "finite": bool(torch.isfinite(logits).all().item()),
                "forward_seconds": round(elapsed, 3),
                "status": "PASS",
            })
            del logits
        except RuntimeError as exc:
            results.append({
                "sequence": index,
                "amino_acids": len(sequence),
                "status": "FAILED",
                "error": str(exc),
            })
            del inputs
            clear_torch_memory()
            break
        del inputs
        clear_torch_memory()
    return results


def test_cnn_gradient_flow(model, tokenizer, sequence: str, device=None) -> dict:
    """Check that the CNN head receives finite gradients on a real encoder batch."""
    device = device or get_device()
    model.train()
    inputs = tokenize_sequence(tokenizer, sequence, device)
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
    targets = torch.zeros_like(logits)
    targets[:, 0] = 1.0
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    loss.backward()
    checked = {}
    for name in ("conv1.weight", "conv2.weight", "classifier.weight"):
        parameter = dict(model.named_parameters())[name]
        checked[name] = bool(parameter.grad is not None and torch.isfinite(parameter.grad).all().item())
    encoder_gradients = any(p.grad is not None for p in model.encoder.parameters())
    model.zero_grad(set_to_none=True)
    model.eval()
    del inputs, logits, targets, loss
    if not all(checked.values()):
        raise AssertionError(f"CNN gradient check failed: {checked}")
    return {"loss_finite": True, "cnn_gradients_finite": checked,
            "encoder_received_gradients": encoder_gradients}


def clear_torch_memory() -> None:
    """Run garbage collection and clear cached accelerator allocations.

    This does not delete live tensors or variables owned by the caller.
    """
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def clear_memory() -> dict:
    """Collect unreferenced objects and release cached accelerator memory.

    This cannot delete variables held by the caller's notebook namespace.
    Delete those variables explicitly before calling this function.
    """
    clear_torch_memory()
    return memory_report()


# ---------------------------------------------------------------------------
# 13. Optional all-in-one diagnostics and script entry point
# ---------------------------------------------------------------------------

def run_preflight(
    app=None,
    model_name: str = MODEL_NAME,
    identity: str = "split30",
    fold: int = 0,
    run_model_diagnostics: bool = False,
    diagnostic_num_labels: int = 5,
    notebook_namespace: dict | None = None,
    min_available_ram_gb: float = 6.0,
) -> dict:
    """Run environment, application, dataset and optional Ankh/CNN diagnostics.

    Model diagnostics are opt-in because loading Ankh consumes substantial
    unified memory. The diagnostic CNN head uses a temporary label count and
    is not a trained model or an evaluation of predictive performance.
    """
    app = app or load_application()
    report = {
        "environment": environment_report(),
        "backup": backup_application(),
        "application_integrity": verify_application_integrity(),
        "application_interface": inspect_application(app),
        "dataset": inspect_dataset(identity=identity, folds=fold + 1),
        "overlap": inspect_overlap(identity=identity, fold=fold),
    }
    if not run_model_diagnostics:
        return report

    load_check = model_load_preflight(
        notebook_namespace=notebook_namespace,
        min_available_ram_gb=min_available_ram_gb,
    )
    report["model_load_preflight"] = load_check
    if not load_check["safe_to_load"]:
        report["model_diagnostics_status"] = "BLOCKED_BY_PREFLIGHT"
        print("\nMODEL DIAGNOSTICS BLOCKED")
        print(load_check["reason"])
        print(load_check["recommendation"])
        return report

    device = get_device()
    train_df, _ = load_fold(identity, fold)
    sequences = select_test_sequences(train_df, sequence_key="Sequence")
    tokenizer = encoder = cnn = None
    try:
        tokenizer = load_tokenizer(model_name)
        encoder = load_encoder(model_name, device=device, freeze=True)
        report["tokenization"] = inspect_tokenization(
            tokenizer, sequences, tokenize_sequences(tokenizer, sequences)
        )
        report["encoder_forward"] = test_encoder(
            encoder, tokenizer, sequences, device=device
        )
        cnn = build_cnn_model(
            app, encoder, num_labels=diagnostic_num_labels, device=device
        )
        report["cnn_parameters"] = {
            "total": sum(parameter.numel() for parameter in cnn.parameters()),
            "trainable": sum(
                parameter.numel() for parameter in cnn.parameters()
                if parameter.requires_grad
            ),
        }
        report["cnn_forward"] = test_cnn(cnn, tokenizer, sequences, device=device)
        if not report["cnn_forward"] or any(item["status"] != "PASS" for item in report["cnn_forward"]):
            raise RuntimeError("At least one diagnostic CNN forward pass failed.")
        report["cnn_gradient_flow"] = test_cnn_gradient_flow(
            cnn, tokenizer, sequences[0], device=device
        )
        report["model_diagnostics_status"] = "PASS"
    except Exception as exc:
        report["model_diagnostics_status"] = "FAILED"
        report["model_diagnostics_error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        # Release only objects created locally by this diagnostic call.
        del cnn, encoder, tokenizer
        clear_torch_memory()
        report["memory_after_diagnostics"] = memory_report()
    return report


def print_application_inspection(results: dict | None = None, app_path: Path = APP_PATH) -> dict:
    """Display CLI, record-validation, Config, and actual prepared-record schemas."""
    source = Path(app_path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    inspected = {}
    print("APPLICATION SOURCE INSPECTION")
    for name in ("parse_args", "validate_and_extract"):
        if name in functions:
            snippet = ast.get_source_segment(source, functions[name])
            inspected[name] = snippet
            print(f"\n--- {name} ---\n{snippet}")
    if "Config" in classes:
        snippet = ast.get_source_segment(source, classes["Config"])
        inspected["Config"] = snippet
        print(f"\n--- Config ---\n{snippet}")
    if results is not None:
        print("\nPREPARED RECORD SCHEMAS")
        for name, records in (("train", results["train_records_final"]),
                              ("validation", results["valid_records"]),
                              ("test", results["test_records"])):
            first = records[0] if records else {}
            preview = {key: (value[:100] + "..." if isinstance(value, str) and len(value) > 100 else value)
                       for key, value in first.items()}
            print(f"{name}: {len(records):,} records | keys={list(first)} | first={preview}")
            inspected[f"{name}_record_count"] = len(records)
    return inspected


def inspect_notebook_state(namespace: dict | None = None, app_path: Path = APP_PATH) -> dict:
    """Report runtime/device memory and whether model objects remain in notebook globals."""
    namespace = namespace or {}
    report = {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "mps_built": bool(torch.backends.mps.is_built()),
        "cuda_available": bool(torch.cuda.is_available()),
        "application_path": str(app_path),
        "application_exists": Path(app_path).exists(),
        "notebook_model_objects": {name: name in namespace
                                    for name in ("cnn_model", "encoder", "model", "tokenizer")},
        "memory": memory_report(),
        "model_load_preflight": model_load_preflight(
            notebook_namespace=namespace, min_available_ram_gb=6.0
        ),
    }
    print("NOTEBOOK RUNTIME STATE")
    for key, value in report.items():
        print(f"{key:26}: {value}")
    return report


def run_validation_suite(
    results: dict | None = None,
    app_path: Path = APP_PATH,
    report_path: Path | None = None,
    expected_benchmark_rows: tuple[int, int] | None = (496, 503),
    expected_split_sizes: tuple[int, int, int] | None = (7303, 812, 1648),
    expected_target_shape: tuple[int, int] | None = (812, 2808),
    expected_label_count: int | None = 2808,
) -> dict:
    """Run the integrated regression, data-integrity, benchmark, and CLI tests."""
    report = run_all_tests(
        app_path=app_path, results=results,
        expected_benchmark_rows=expected_benchmark_rows,
        expected_split_sizes=expected_split_sizes,
        expected_target_shape=expected_target_shape,
        expected_label_count=expected_label_count,
    )
    print_test_report(report)
    if report_path is not None:
        save_test_report(report, report_path)
        print(f"\nTest report saved: {Path(report_path)}\n")
    return report


def run_training(
    *,
    output_dir: Path | None = None,
    epochs: int = 10,
    max_length: int = 512,
    batch_size: int = 1,
    model_name: str = "ElnaggarLab/ankh-base",
    freeze_encoder: bool = True,
    max_train_samples: int | None = None,
    max_valid_samples: int | None = None,
    max_test_samples: int | None = None,
    notebook_namespace: dict | None = None,
    min_available_ram_gb: float = 10.0,
    check_memory: bool = True,
) -> dict:
    """Launch the model training application in an isolated Python process.

    The frozen Ankh Base + trainable CNN head is the default baseline for
    memory-constrained Apple Silicon. This runs real training and the app's
    validation-A/B plus official-test evaluation; it is not a smoke test.
    """
    import subprocess
    output_dir = Path(output_dir or (RSI_DIR / "outputs" / "ankh_cnn_baseline"))
    required = [OUTPUT_DIR / "train.json", OUTPUT_DIR / "valid.json", OUTPUT_DIR / "test.json"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Prepared JSON files are missing: " + ", ".join(missing))
    if check_memory:
        gate = model_load_preflight(
            notebook_namespace=notebook_namespace,
            min_available_ram_gb=min_available_ram_gb,
        )
        if not gate["safe_to_load"]:
            raise RuntimeError(
                "Training blocked by memory preflight: " + gate["reason"] + " " + gate["recommendation"]
            )
    command = [
        sys.executable, "-u", str(APP_PATH),
        "--train", str(required[0]), "--valid", str(required[1]), "--test", str(required[2]),
        "--output-dir", str(output_dir), "--epochs", str(int(epochs)),
        "--max-length", str(int(max_length)), "--batch-size", str(int(batch_size)),
        "--model-name", model_name,
    ]
    if freeze_encoder:
        command.append("--freeze-encoder")
    for flag, value in (("--max-train-samples", max_train_samples),
                        ("--max-valid-samples", max_valid_samples),
                        ("--max-test-samples", max_test_samples)):
        if value is not None:
            command.extend([flag, str(int(value))])
    print("Training command:", " ".join(command))
    '''
    completed = subprocess.run(command, cwd=str(RSI_DIR), text=True, check=False)
    report = {"command": command, "returncode": completed.returncode,
              "output_dir": str(output_dir), "succeeded": completed.returncode == 0}
    if completed.returncode != 0:
        raise RuntimeError(f"Training process failed with exit code {completed.returncode}.")
    '''
    output_dir.mkdir(parents=True, exist_ok=True)

    # Capture the child process output so failures are diagnosable.
    completed = subprocess.run(
         command,
         cwd=str(RSI_DIR),
         text=True,
         capture_output=True,
         check=False,
    )

    log_path = output_dir / "training_subprocess.log"
    log_path.write_text(
        "===== STDOUT =====\n"
        + (completed.stdout or "")
        + "\n===== STDERR =====\n"
        + (completed.stderr or "")
    )

    report = {
        "command": command,
        "returncode": completed.returncode,
        "output_dir": str(output_dir),
        "log_path": str(log_path),
        "succeeded": completed.returncode == 0,
    }

    if completed.returncode != 0:
        
        stderr_tail = "\n".join((completed.stderr or "").splitlines()[-100:])
        stdout_tail = "\n".join((completed.stdout or "").splitlines()[-40:])

        raise RuntimeError(
            f"Training process failed with exit code {completed.returncode}.\n"
            f"Full log: {log_path}\n\n"
            f"===== STDERR (last 100 lines) =====\n{stderr_tail}\n\n"
            f"===== STDOUT (last 40 lines) =====\n{stdout_tail}"
        )

    print(completed.stdout)
    report["artifacts"] = validate_training_artifacts(output_dir)
    return report


def validate_training_artifacts(output_dir: Path) -> dict:
    """Check expected checkpoint, labels, history, config, and final metrics."""
    output_dir = Path(output_dir)
    paths = {
        "checkpoint": output_dir / "checkpoints" / "best_model.pt",
        "labels": output_dir / "labels.json",
        "config": output_dir / "config.json",
        "history": output_dir / "results" / "training_history.csv",
        "summary": output_dir / "results" / "test_summary.json",
    }
    missing = [name for name, path in paths.items() if not path.exists() or path.stat().st_size == 0]
    if missing:
        raise AssertionError(f"Training artifacts missing or empty: {missing}")
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    labels = json.loads(paths["labels"].read_text(encoding="utf-8"))
    history = pd.read_csv(paths["history"])
    required_metrics = {"macro_f1_evaluable", "micro_f1", "macro_auprc", "hierarchical_f1"}
    test_metrics = summary.get("test_metrics", {})
    if not required_metrics.issubset(test_metrics):
        raise AssertionError(f"Official-test summary missing metrics: {sorted(required_metrics - set(test_metrics))}")
    validation = summary.get("validation_benchmarks", {})
    for key in ("benchmark_a_metrics", "benchmark_b_metrics", "benchmark_a_rows", "benchmark_b_rows"):
        if key not in validation:
            raise AssertionError(f"Training summary missing validation benchmark field: {key}")
    if not validation["benchmark_a_rows"] <= validation["benchmark_b_rows"]:
        raise AssertionError("Benchmark A must be a subset of Benchmark B.")
    if len(labels) != int(summary["num_ec_labels"]):
        raise AssertionError("Saved label vocabulary size disagrees with training summary.")
    if history.empty:
        raise AssertionError("Training history is empty.")
    return {"files": {k: str(v) for k, v in paths.items()},
            "checkpoint_bytes": paths["checkpoint"].stat().st_size,
            "label_count": len(labels), "history_epochs": len(history),
            "best_epoch": summary["best_epoch"],
            "benchmark_a_rows": validation["benchmark_a_rows"],
            "benchmark_b_rows": validation["benchmark_b_rows"],
            "official_test_metrics": test_metrics}

def run_full_workflow(
    *,
    app=None,
    run_model_diagnostics: bool = False,
    save_outputs: bool = True,
    report_path: Path | None = None,
    notebook_namespace: dict | None = None,
    **pipeline_kwargs,
) -> dict:
    """Run data preparation, all automated checks, and optional Ankh/CNN tests.

    The model diagnostics are opt-in because they load Ankh and allocate
    substantial unified memory. This function does not train the classifier.
    """
    print("=" * 78)
    print("RSI-ENZYME | DATA PREPARATION + BENCHMARKS + VALIDATION")
    print("=" * 78)
    print("Component A: Prepare source data, annotations, split, label vocabulary, and validation benchmarks.")
    results = run_pipeline(app=app, save_outputs=save_outputs, **pipeline_kwargs)
    print_pipeline_summary(results)
    application_inspection = print_application_inspection(results=results)
    notebook_state = inspect_notebook_state(notebook_namespace)

    print("\nComponent B: Run static source checks, controlled metric tests, annotation-mask tests, benchmark reconstruction, split integrity, CLI, and environment checks.")
    test_report = run_validation_suite(
        results=results,
        report_path=report_path or (Path(pipeline_kwargs.get("output_dir", OUTPUT_DIR)) / "validation_test_report.json"),
    )

    diagnostics = None
    if run_model_diagnostics:
        print("\nComponent C: Load the configured Ankh checkpoint and run tokenizer, encoder, and diagnostic CNN forward passes.")
        diagnostics = run_preflight(
            app=results["app"],
            run_model_diagnostics=True,
            notebook_namespace=notebook_namespace,
        )
    else:
        print("\nComponent C: Ankh/CNN forward diagnostics not run. Set run_model_diagnostics=True after confirming memory availability.")

    return {"pipeline": results, "tests": test_report,
            "application_inspection": application_inspection,
            "notebook_state": notebook_state,
            "model_diagnostics": diagnostics}



# ---------------------------------------------------------------------------
# INTEGRATED TEST SUITE (formerly rsi_pipeline_tests.py)
# ---------------------------------------------------------------------------

import os
import subprocess
class TestSkipped(RuntimeError):
    pass


def _extract_functions(path: Path, names: list[str]) -> dict:
    """Compile selected pure functions without importing heavy model dependencies."""
    source = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    found = {node.name for node in selected}
    missing = set(names) - found
    if missing:
        raise AssertionError(f"Missing functions for isolated tests: {sorted(missing)}")
    namespace = {"np": np}
    try:
        from sklearn.metrics import f1_score, average_precision_score
        namespace.update({"f1_score": f1_score, "average_precision_score": average_precision_score})
    except ImportError as exc:
        raise TestSkipped(f"scikit-learn unavailable: {exc}")
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def _check(name: str, fn, report: dict) -> None:
    started = time.perf_counter()
    try:
        details = fn()
        report["tests"].append({
            "name": name, "status": "PASS",
            "seconds": round(time.perf_counter() - started, 4),
            "details": details,
        })
    except TestSkipped as exc:
        report["tests"].append({
            "name": name, "status": "SKIP",
            "seconds": round(time.perf_counter() - started, 4),
            "reason": str(exc),
        })
    except Exception as exc:
        report["tests"].append({
            "name": name, "status": "FAIL",
            "seconds": round(time.perf_counter() - started, 4),
            "error": f"{type(exc).__name__}: {exc}",
        })


def test_application_structure(app_path: Path) -> dict:
    source = Path(app_path).read_text(encoding="utf-8")
    compile(source, str(app_path), "exec")
    tree = ast.parse(source)
    functions = {
        node.name: node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    required = ["main", "calculate_masked_metrics", "predict", "train_one_epoch",
                "encode_annotations", "build_label_vocabulary"]
    missing = [name for name in required if name not in functions]
    if missing:
        raise AssertionError(f"Missing application functions: {missing}")

    metric_source = ast.get_source_segment(source, functions["calculate_masked_metrics"])
    metric_terms = ["macro_f1_evaluable", "num_observed_classes",
                    "num_evaluable_classes", "macro_auprc", "hierarchical_f1"]
    missing_metrics = [term for term in metric_terms if term not in metric_source]
    if missing_metrics:
        raise AssertionError(f"Updated metric implementation missing: {missing_metrics}")

    main_source = ast.get_source_segment(source, functions["main"])
    main_terms = ["val_a_masks", "val_b_masks", "test_eval_masks",
                  "macro_f1_evaluable", "benchmark_a_metrics",
                  "benchmark_b_metrics", "test_metrics"]
    missing_main = [term for term in main_terms if term not in main_source]
    if missing_main:
        raise AssertionError(f"Benchmark/checkpoint integration missing: {missing_main}")
    if 'score = val_metrics["macro_f1"]' in main_source:
        raise AssertionError("Old macro-F1 checkpoint-selection criterion remains")
    return {"functions": len(functions), "required_functions": required,
            "updated_metrics": metric_terms, "main_integrations": main_terms}


def test_metric_function(app_path: Path) -> dict:
    namespace = _extract_functions(app_path, ["expand_ec_hierarchy", "calculate_masked_metrics"])
    metric_fn = namespace["calculate_masked_metrics"]
    labels = ["1.1.1.1", "2.2.2.2", "3.3.3.3"]
    y_true = np.array([[1,0,0],[0,0,1],[1,0,0],[0,0,1]], dtype=np.int32)
    probs = np.array([[.90,.80,.10],[.10,.70,.90],[.70,.30,.20],[.20,.60,.80]], dtype=np.float32)
    masks = np.ones_like(y_true, dtype=np.int32)
    masks[3, :] = 0
    metrics = metric_fn(y_true, probs, masks, labels, .5)
    for key in ("num_observed_classes", "num_evaluable_classes", "macro_auprc"):
        if key not in metrics:
            raise AssertionError(f"Metric result missing key: {key}")
    if metrics["num_observed_classes"] != 3 or metrics["num_evaluable_classes"] != 2:
        raise AssertionError(f"Unexpected class counts: {metrics}")
    if not np.isfinite(metrics["macro_auprc"]):
        raise AssertionError("Macro-AUPRC is not finite")
    changed_y, changed_probs = y_true.copy(), probs.copy()
    changed_y[3, :] = [1,1,1]
    changed_probs[3, :] = [.99,.99,.99]
    changed = metric_fn(changed_y, changed_probs, masks, labels, .5)
    for key in metrics:
        if not np.isclose(metrics[key], changed[key], equal_nan=True):
            raise AssertionError(f"Fully masked row changed metric {key}")
    return {"metrics": metrics, "masked_row_invariance": True}


def test_partial_annotation_masks(app_path: Path) -> dict:
    namespace = _extract_functions(app_path, ["is_complete_ec", "encode_annotations"])
    labels = ["1.1.1.1", "1.1.1.2", "2.2.2.2"]
    y, mask, info = namespace["encode_annotations"](
        [["1.1.1.1", "9.9.9.9", "1.1.-.-"]], labels
    )
    expected_y = np.array([[1,0,0]], dtype=np.float32)
    expected_mask = np.array([[1,0,1]], dtype=np.float32)
    if not np.array_equal(y, expected_y):
        raise AssertionError(f"Unexpected target vector: {y}")
    if not np.array_equal(mask, expected_mask):
        raise AssertionError(f"Unexpected mask: {mask}; explicit positives must remain supervised")
    if info.get("unseen_complete_annotations") != 1:
        raise AssertionError(f"Unexpected unseen annotation count: {info}")
    return {"targets": y.tolist(), "masks": mask.tolist(), "annotation_info": info}


def test_metric_call_signatures(app_path: Path) -> dict:
    source = Path(app_path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name)
             and node.func.id == "calculate_masked_metrics"]
    if len(calls) < 3:
        raise AssertionError(f"Expected >=3 metric calls, found {len(calls)}")
    for call in calls:
        if len(call.args) != 5 or call.keywords:
            raise AssertionError(f"Metric call at line {call.lineno} does not use five positional arguments")
    return {"metric_calls": len(calls), "lines": [c.lineno for c in calls]}


def test_benchmark_reconstruction(results: dict, expected_rows=(496, 503), expected_shape=(812, 2808)) -> dict:
    if results is None:
        raise TestSkipped("Prepared pipeline results were not supplied; run_pipeline() is required")
    b = results["validation_benchmarks"]
    annotations = b["valid_annotations"]
    labels = set(results["label_vocab"])
    expected_a = np.zeros(len(annotations), dtype=bool)
    expected_b = np.zeros(len(annotations), dtype=bool)
    for i, row in enumerate(annotations):
        complete = {ec for ec in row if results["app"].is_complete_ec(ec)}
        known, unseen = complete & labels, complete - labels
        expected_b[i] = bool(known)
        expected_a[i] = bool(known) and not unseen
    base = b["valid_base_mask"]
    a_mask, b_mask = base.copy(), base.copy()
    a_mask[~expected_a] = 0
    b_mask[~expected_b] = 0
    if expected_shape and b["valid_targets"].shape != expected_shape:
        raise AssertionError(f"Expected target shape {expected_shape}, got {b['valid_targets'].shape}")
    if not np.array_equal(expected_a, b["benchmark_a_rows"]):
        raise AssertionError("Strict benchmark row mask differs from independent reconstruction")
    if not np.array_equal(expected_b, b["benchmark_b_rows"]):
        raise AssertionError("Broad benchmark row mask differs from independent reconstruction")
    if not np.array_equal(a_mask, b["benchmark_a_mask"]):
        raise AssertionError("Strict benchmark mask differs from independent reconstruction")
    if not np.array_equal(b_mask, b["benchmark_b_mask"]):
        raise AssertionError("Broad benchmark mask differs from independent reconstruction")
    if expected_rows and (int(expected_a.sum()), int(expected_b.sum())) != expected_rows:
        raise AssertionError(f"Expected benchmark sizes {expected_rows}, got {(int(expected_a.sum()), int(expected_b.sum()))}")
    if np.any(expected_a & ~expected_b):
        raise AssertionError("Strict benchmark is not a subset of broad benchmark")
    return {"validation_shape": b["valid_targets"].shape,
            "strict_rows": int(expected_a.sum()), "broad_rows": int(expected_b.sum()),
            "excluded_from_broad": int((~expected_b).sum()),
            "strict_known_entries": int(a_mask.sum()), "broad_known_entries": int(b_mask.sum())}


def test_split_encodings(results: dict, expected_sizes=(7303, 812, 1648), expected_labels=2808) -> dict:
    if results is None:
        raise TestSkipped("Prepared pipeline results were not supplied; run_pipeline() is required")
    app = results["app"]
    vocab = results["label_vocab"]
    encoded = {}
    for name, records in (("train", results["train_records_final"]),
                          ("valid", results["valid_records"]),
                          ("test", results["test_records"])):
        annotations = [app.normalize_ec(r["ec_numbers"]) for r in records]
        y, mask, info = app.encode_annotations(annotations, vocab)
        if np.any(mask[y == 1] != 1):
            raise AssertionError(f"Known positive labels are masked in {name}")
        encoded[name] = {"shape": y.shape, "known_entries": int(mask.sum()),
                         "unseen_complete": info["unseen_complete_annotations"]}
    sizes = tuple(encoded[k]["shape"][0] for k in ("train", "valid", "test"))
    if expected_sizes and sizes != expected_sizes:
        raise AssertionError(f"Expected split sizes {expected_sizes}, got {sizes}")
    if expected_labels and encoded["train"]["shape"][1] != expected_labels:
        raise AssertionError(f"Expected {expected_labels} labels, got {encoded['train']['shape'][1]}")
    return encoded


def test_synthetic_benchmark_builder() -> dict:
    """Exercise the actual pipeline benchmark builder on a tiny controlled fixture."""
    pipeline_path = Path(__file__).with_name("rsi_pipeline_consolidated.py")
    spec = importlib.util.spec_from_file_location("rsi_pipeline_for_synthetic_test", pipeline_path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"Cannot load pipeline module: {pipeline_path}")
    pipeline = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pipeline
    spec.loader.exec_module(pipeline)

    class ToyApp:
        @staticmethod
        def normalize_ec(value):
            return sorted(set(value if isinstance(value, list) else [value]))

        @staticmethod
        def is_complete_ec(value):
            parts = value.split(".")
            return len(parts) == 4 and all(part.isdigit() for part in parts)

        @staticmethod
        def encode_annotations(rows, labels):
            lookup = {label: i for i, label in enumerate(labels)}
            targets = np.zeros((len(rows), len(labels)), dtype=np.float32)
            masks = np.ones_like(targets)
            unseen = 0
            for row_i, annotations in enumerate(rows):
                positives, partials = [], []
                for ec in annotations:
                    parts = ec.split(".")
                    if all(part.isdigit() for part in parts):
                        if ec in lookup:
                            targets[row_i, lookup[ec]] = 1
                            positives.append(lookup[ec])
                        else:
                            unseen += 1
                    else:
                        partials.append(parts)
                for parts in partials:
                    for col, label in enumerate(labels):
                        candidate = label.split(".")
                        if all(a == "-" or a == b for a, b in zip(parts, candidate)):
                            masks[row_i, col] = 0
                for col in positives:
                    masks[row_i, col] = 1
            return targets, masks, {"unseen_complete_annotations": unseen}

    records = [
        {"primary": "AAA", "ec_numbers": ["1.1.1.1"]},
        {"primary": "BBB", "ec_numbers": ["1.1.1.1", "9.9.9.9"]},
        {"primary": "CCC", "ec_numbers": ["1.1.-.-"]},
        {"primary": "DDD", "ec_numbers": ["1.1.1.2", "1.1.-.-"]},
    ]
    benchmark = pipeline.build_validation_benchmarks(
        records, ["1.1.1.1", "1.1.1.2"], ToyApp
    )
    expected_a = [True, False, False, True]
    expected_b = [True, True, False, True]
    if benchmark["benchmark_a_rows"].tolist() != expected_a:
        raise AssertionError("Synthetic strict benchmark population is incorrect")
    if benchmark["benchmark_b_rows"].tolist() != expected_b:
        raise AssertionError("Synthetic broad benchmark population is incorrect")
    if np.any(benchmark["valid_base_mask"][benchmark["valid_targets"] == 1] != 1):
        raise AssertionError("Synthetic explicit positive was masked")
    return {"strict_rows": int(sum(expected_a)), "broad_rows": int(sum(expected_b)),
            "target_shape": benchmark["valid_targets"].shape}


def test_cli(app_path: Path) -> dict:
    result = subprocess.run([sys.executable, str(app_path), "--help"],
                            capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        if "No module named 'transformers'" in result.stderr:
            raise TestSkipped("transformers is not installed in this execution environment")
        raise AssertionError(result.stderr)
    for flag in ("--train", "--valid", "--test", "--freeze-encoder"):
        if flag not in result.stdout:
            raise AssertionError(f"CLI help missing {flag}")
    return {"return_code": result.returncode,
            "required_flags": ["--train", "--valid", "--test", "--freeze-encoder"]}


def test_runtime_environment() -> dict:
    import torch
    report = {"python": sys.executable, "python_version": platform.python_version(),
              "platform": platform.platform(), "torch": torch.__version__,
              "mps_built": bool(torch.backends.mps.is_built()),
              "mps_available": bool(torch.backends.mps.is_available()),
              "cuda_available": bool(torch.cuda.is_available()),
              "cwd": os.getcwd()}
    if torch.backends.mps.is_available():
        report["mps_allocated_gb"] = round(torch.mps.current_allocated_memory() / 1024**3, 3)
        report["mps_driver_allocated_gb"] = round(torch.mps.driver_allocated_memory() / 1024**3, 3)
    return report


def test_source_inspection(app_path: Path) -> dict:
    source = Path(app_path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    top_functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    result = {}
    for name in ("parse_args", "validate_and_extract", "main", "calculate_masked_metrics"):
        if name in top_functions:
            result[name] = ast.get_source_segment(source, top_functions[name])
    if "Config" in classes:
        result["Config"] = ast.get_source_segment(source, classes["Config"])
    return {"inspected_sections": list(result), "source_characters": len(source)}


def test_app_benchmark_mask_logic(app_path: Path) -> dict:
    """Test strict/broad model validation masks independently on a tiny fixture."""
    namespace = _extract_functions(
        app_path,
        ["is_complete_ec", "build_validation_benchmark_masks"],
    )
    builder = namespace["build_validation_benchmark_masks"]
    annotations = [
        ["1.1.1.1"],
        ["1.1.1.1", "9.9.9.9"],
        ["1.1.-.-"],
        ["1.1.1.2", "1.1.-.-"],
    ]
    labels = ["1.1.1.1", "1.1.1.2"]
    base = np.ones((4, 2), dtype=np.float32)
    base[2, :] = 0.0
    base[3, 0] = 0.0
    base[3, 1] = 1.0
    a_mask, b_mask, a_rows, b_rows = builder(annotations, labels, base)
    if a_rows.tolist() != [True, False, False, True]:
        raise AssertionError(f"Unexpected strict benchmark rows: {a_rows.tolist()}")
    if b_rows.tolist() != [True, True, False, True]:
        raise AssertionError(f"Unexpected broad benchmark rows: {b_rows.tolist()}")
    if not np.array_equal(a_mask[3], base[3]) or not np.array_equal(b_mask[3], base[3]):
        raise AssertionError("Partial annotation mask was not preserved for eligible row.")
    if np.any(a_mask > b_mask):
        raise AssertionError("Strict benchmark mask must be a subset of broad mask.")
    return {"benchmark_a_rows": int(a_rows.sum()), "benchmark_b_rows": int(b_rows.sum()),
            "partial_mask_preserved": True}


def test_cnn_architecture_synthetic(app_path: Path) -> dict:
    """Exercise the actual CNN class with a tiny synthetic encoder, without HF weights."""
    source = Path(app_path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    node = next((n for n in tree.body if isinstance(n, ast.ClassDef)
                 and n.name == "AnkhCNNForMultiLabelEC"), None)
    if node is None:
        raise AssertionError("AnkhCNNForMultiLabelEC class not found")
    namespace = {"torch": __import__("torch"), "nn": __import__("torch").nn}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(app_path), "exec"), namespace)
    torch = namespace["torch"]
    class TinyEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Config", (), {"hidden_size": 12})()
            self.embedding = torch.nn.Embedding(32, 12)
        def forward(self, input_ids, attention_mask):
            return type("Output", (), {"last_hidden_state": self.embedding(input_ids)})()
    model = namespace["AnkhCNNForMultiLabelEC"](
        TinyEncoder(), num_labels=4, channels=8, dropout=0.0
    )
    input_ids = torch.randint(0, 32, (2, 9))
    attention_mask = torch.ones_like(input_ids)
    logits = model(input_ids=input_ids, attention_mask=attention_mask)
    if logits.shape != (2, 4) or not torch.isfinite(logits).all():
        raise AssertionError(f"Unexpected synthetic CNN output: {tuple(logits.shape)}")
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits))
    loss.backward()
    required = (model.conv1.weight, model.conv2.weight, model.classifier.weight)
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in required):
        raise AssertionError("Synthetic CNN head did not receive finite gradients.")
    return {"logits_shape": tuple(logits.shape), "finite_logits": True,
            "finite_head_gradients": True, "loss": float(loss.detach())}


def run_all_tests(app_path: Path, results: dict | None = None,
                  expected_benchmark_rows=(496, 503),
                  expected_split_sizes=(7303, 812, 1648),
                  expected_target_shape=(812, 2808),
                  expected_label_count=2808) -> dict:
    """Execute all applicable checks and return a machine-readable report."""
    report: dict[str, Any] = {"app_path": str(app_path), "tests": []}
    _check("T1_application_structure_and_checkpoint_selection",
           lambda: test_application_structure(app_path), report)
    _check("T2B_controlled_masked_metrics",
           lambda: test_metric_function(app_path), report)
    _check("T4_partial_annotation_masking",
           lambda: test_partial_annotation_masks(app_path), report)
    _check("T_metric_call_signatures",
           lambda: test_metric_call_signatures(app_path), report)
    _check("T_synthetic_benchmark_builder", test_synthetic_benchmark_builder, report)
    _check("T_app_benchmark_A_B_mask_logic",
           lambda: test_app_benchmark_mask_logic(app_path), report)
    _check("T_synthetic_CNN_forward_and_gradient",
           lambda: test_cnn_architecture_synthetic(app_path), report)
    _check("T2A_independent_validation_benchmark_reconstruction",
           lambda: test_benchmark_reconstruction(results, expected_benchmark_rows,
                                                 expected_target_shape), report)
    _check("T5_reencode_all_splits_and_known_positive_integrity",
           lambda: test_split_encodings(results, expected_split_sizes,
                                        expected_label_count), report)
    _check("T_CLI_help_and_required_arguments",
           lambda: test_cli(app_path), report)
    _check("T_runtime_environment", test_runtime_environment, report)
    _check("T_source_and_configuration_inspection",
           lambda: test_source_inspection(app_path), report)
    report["passed"] = sum(t["status"] == "PASS" for t in report["tests"])
    report["failed"] = sum(t["status"] == "FAIL" for t in report["tests"])
    report["skipped"] = sum(t["status"] == "SKIP" for t in report["tests"])
    report["total"] = len(report["tests"])
    report["overall"] = ("PASS" if report["failed"] == 0 and report["skipped"] == 0
                         else "PASS_WITH_SKIPS" if report["failed"] == 0
                         else "ATTENTION_REQUIRED")
    return report


def print_test_report(report: dict) -> None:
    print("=" * 76)
    print("RSI-ENZYME AUTOMATED VALIDATION REPORT")
    print("=" * 76)
    for item in report["tests"]:
        print(f"[{item['status']}] {item['name']} ({item['seconds']:.3f}s)")
        if item["status"] == "FAIL":
            print("       ", item["error"])
        elif item["status"] == "SKIP":
            print("       ", item["reason"])
        elif item.get("details"):
            print("       ", item["details"])
    print("-" * 76)
    print(f"RESULT: {report['overall']} | PASS={report['passed']} FAIL={report['failed']} SKIP={report['skipped']} TOTAL={report['total']}")


def save_test_report(report: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return path


if __name__ == "__main__":
    run_full_workflow(report_path=OUTPUT_DIR / "validation_test_report.json")
