
"""Validation-only inference for RSI threshold calibration.

Loads an existing baseline checkpoint and predicts on the validation split.
It never loads the training or official test datasets and never modifies
the checkpoint, model weights, or original application pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, T5EncoderModel

import rsi_enzyme_ankh_cnn_multilabel as pipeline


def run_validation_inference(
    baseline_dir: str | Path,
    validation_path: str | Path,
) -> dict[str, Any]:
    """Generate baseline predictions and benchmark masks on validation only."""

    baseline_dir = Path(baseline_dir)
    validation_path = Path(validation_path)

    config_path = baseline_dir / "config.json"
    labels_path = baseline_dir / "labels.json"
    checkpoint_path = baseline_dir / "checkpoints" / "best_model.pt"

    for path in (config_path, labels_path, checkpoint_path, validation_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required calibration input not found: {path}")

    with config_path.open("r", encoding="utf-8") as handle:
        config_data = json.load(handle)

    with labels_path.open("r", encoding="utf-8") as handle:
        labels = json.load(handle)

    if not isinstance(labels, list) or not labels:
        raise ValueError("Baseline label vocabulary must be a non-empty list.")

    if len(labels) != len(set(labels)):
        raise ValueError("Baseline label vocabulary contains duplicate labels.")

    cfg = pipeline.Config(**config_data)

    if cfg.max_valid_samples is not None:
        raise ValueError(
            "Baseline config specifies max_valid_samples. "
            "This adapter requires the complete validation dataset."
        )

    if cfg.batch_size < 1 or cfg.max_length < 1:
        raise ValueError("Invalid baseline batch_size or max_length.")

    # Load validation records only. Do not call pipeline.main().
    records = pipeline.load_records(validation_path)

    sequences, annotations = pipeline.validate_and_extract(
        records, cfg, "validation"
    )

    if not sequences:
        raise ValueError("Validation dataset contains no records.")

    y_valid, base_mask, annotation_info = pipeline.encode_annotations(
        annotations, labels
    )

    # Reconstruct benchmark populations using the baseline vocabulary.
    benchmark_a_mask, benchmark_b_mask, benchmark_a_rows, benchmark_b_rows = (
        pipeline.build_validation_benchmark_masks(
            annotations, labels, base_mask
        )
    )

    if not np.any(benchmark_a_rows):
        raise ValueError("Benchmark A contains no eligible validation rows.")

    if not np.any(benchmark_b_rows):
        raise ValueError("Benchmark B contains no eligible validation rows.")

    if np.any(benchmark_a_rows & ~benchmark_b_rows):
        raise AssertionError("Benchmark A must be a subset of Benchmark B.")

    device = pipeline.select_device()

    # Load the exact baseline architecture.
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_name,
        trust_remote_code=True,
    )

    encoder = T5EncoderModel.from_pretrained(
        cfg.model_name,
        trust_remote_code=True,
    )

    for parameter in encoder.parameters():
        parameter.requires_grad = False

    model = pipeline.AnkhCNNForMultiLabelEC(
        encoder=encoder,
        num_labels=len(labels),
        channels=cfg.cnn_channels,
        dropout=cfg.dropout,
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Unexpected checkpoint format.")

    checkpoint_labels = checkpoint.get("labels")
    if checkpoint_labels is not None and checkpoint_labels != labels:
        raise ValueError(
            "Checkpoint label ordering does not match baseline labels.json."
        )

    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint is missing model_state_dict.")

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    dataset = pipeline.ProteinDataset(
        sequences,
        y_valid,
        base_mask,
    )

    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=pipeline.make_collate_fn(tokenizer, cfg.max_length),
    )

    probabilities, targets, masks, latency = pipeline.predict(
        model, loader, device
    )

    # Guard against accidental row or label misalignment.
    expected_shape = (len(records), len(labels))

    if probabilities.shape != expected_shape:
        raise ValueError(
            f"Prediction shape {probabilities.shape} does not match "
            f"expected shape {expected_shape}."
        )

    if targets.shape != expected_shape or masks.shape != expected_shape:
        raise ValueError("Validation target or mask shape is inconsistent.")

    if not np.array_equal(targets, y_valid):
        raise AssertionError("Inference targets differ from encoded validation targets.")

    if not np.array_equal(masks, base_mask):
        raise AssertionError("Inference masks differ from encoded validation masks.")

    return {
        "y_true": targets,
        "y_prob": probabilities,
        "base_mask": masks,
        "benchmark_a_mask": benchmark_a_mask,
        "benchmark_b_mask": benchmark_b_mask,
        "benchmark_a_rows": benchmark_a_rows,
        "benchmark_b_rows": benchmark_b_rows,
        "labels": labels,
        "metadata": {
            "baseline": baseline_dir.name,
            "dataset": "CLEAN100",
            "evaluation_split": "validation",
            "model_name": cfg.model_name,
            "device": str(device),
            "num_validation_records": len(records),
            "num_labels": len(labels),
            "benchmark_a_rows": int(benchmark_a_rows.sum()),
            "benchmark_b_rows": int(benchmark_b_rows.sum()),
            "unseen_complete_annotations": annotation_info[
                "unseen_complete_annotations"
            ],
            "inference_latency_seconds_per_protein": float(latency),
            "checkpoint": str(checkpoint_path),
            "validation_dataset": str(validation_path),
        },
    }
