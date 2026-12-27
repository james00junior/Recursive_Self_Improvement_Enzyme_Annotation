"""Automated validation suite for the RSI-Enzyme multi-label EC pipeline.

Run from Jupyter:
    import rsi_pipeline_tests as tests
    report = tests.run_all_tests(app_path=pipeline.APP_PATH, results=results)
    tests.print_test_report(report)

The suite separates static source checks, synthetic metric/annotation tests,
actual prepared-data checks, CLI checks, and runtime diagnostics. A skipped
prepared-data test is not reported as a pass.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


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
