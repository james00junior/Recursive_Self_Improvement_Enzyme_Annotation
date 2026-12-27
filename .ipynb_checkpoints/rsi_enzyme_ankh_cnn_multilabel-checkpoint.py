"""RSI-Enzyme: Ankh base + fine-tuned CNN for multi-label EC prediction.

Expected input: JSON arrays (or JSONL) containing protein sequences and EC annotations.
Example record:
    {"primary": "MKK...", "ec_numbers": ["1.1.1.1", "2.7.1.1"]}

Incomplete EC annotations such as "1.1.-.-" are treated as unknown for
matching specific EC labels, not as negative examples. For other labels,
the default assumption is closed-world annotation (absence means negative).
Review this assumption for the source database before scientific use.

Run:
    python rsi_enzyme_ankh_cnn_multilabel.py \
      --train data/enzyme/train.json \
      --valid data/enzyme/valid.json \
      --test data/enzyme/test.json

The default configuration is deliberately conservative for a 16 GB Apple
M2 machine. Full Ankh Base fine-tuning can still exceed available memory;
reduce MAX_LENGTH / BATCH_SIZE or enable gradient checkpointing as needed.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, get_linear_schedule_with_warmup
from transformers import AutoTokenizer, T5EncoderModel


# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------

@dataclass
class Config:
    model_name: str = "ElnaggarLab/ankh-base"
    sequence_column: str = "primary"
    label_column: str = "ec_numbers"
    output_dir: str = "rsi_enzyme_ankh_cnn"
    seed: int = 42
    max_length: int = 512
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    epochs: int = 10
    encoder_learning_rate: float = 1e-5
    head_learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    patience: int = 3
    cnn_channels: int = 256
    dropout: float = 0.2
    threshold: float = 0.5
    num_workers: int = 0
    gradient_checkpointing: bool = True
    freeze_encoder: bool = False
    max_train_samples: int | None = None
    max_valid_samples: int | None = None
    max_test_samples: int | None = None


CFG = Config()


# -----------------------------------------------------------------------------
# REPRODUCIBILITY AND DEVICE
# -----------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def device_memory_gb(device: torch.device) -> float | None:
    """Best-effort peak/current accelerator memory measurement."""
    try:
        if device.type == "mps":
            return float(torch.mps.current_allocated_memory()) / (1024**3)
        if device.type == "cuda":
            return float(torch.cuda.max_memory_allocated(device)) / (1024**3)
    except Exception:
        pass
    return None


# -----------------------------------------------------------------------------
# DATA LOADING AND EC ANNOTATION HANDLING
# -----------------------------------------------------------------------------

EC_PATTERN = re.compile(r"^(\d+|-)\.(\d+|-)\.(\d+|-)\.(\d+|-)$")


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        content = handle.read().strip()
    if not content:
        raise ValueError(f"Dataset file is empty: {path}")
    try:
        data = json.loads(content)
        if isinstance(data, dict):
            # Permit common wrappers without silently guessing arbitrary keys.
            for key in ("data", "records", "examples"):
                if key in data and isinstance(data[key], list):
                    data = data[key]
                    break
        if not isinstance(data, list):
            raise ValueError("JSON dataset must be a list of records.")
        return data
    except json.JSONDecodeError:
        # JSON Lines fallback.
        return [json.loads(line) for line in content.splitlines() if line.strip()]


def normalize_ec(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        # Accept a single EC or common comma/semicolon/pipe-separated strings.
        values = re.split(r"[,;|]", value)
    elif isinstance(value, (list, tuple, set)):
        values = list(value)
    else:
        raise TypeError(f"Unsupported EC annotation type: {type(value).__name__}")

    normalized: list[str] = []
    for item in values:
        ec = str(item).strip().replace("EC:", "").replace("ec:", "")
        if not ec:
            continue
        ec = ec.strip()
        if not EC_PATTERN.match(ec):
            raise ValueError(
                f"Invalid EC annotation {ec!r}. Expected four components, "
                "for example '1.1.1.1' or partial '1.1.-.-'."
            )
        normalized.append(ec)
    return sorted(set(normalized))


def validate_and_extract(records: list[dict[str, Any]], cfg: Config, split: str):
    sequences: list[str] = []
    annotations: list[list[str]] = []
    for i, record in enumerate(records):
        if cfg.sequence_column not in record:
            raise KeyError(
                f"Record {i} in {split} is missing sequence field "
                f"{cfg.sequence_column!r}. Available fields: {list(record)}"
            )
        if cfg.label_column not in record:
            raise KeyError(
                f"Record {i} in {split} is missing EC field "
                f"{cfg.label_column!r}. Available fields: {list(record)}"
            )
        sequence = str(record[cfg.sequence_column]).strip().upper()
        if not sequence:
            raise ValueError(f"Empty protein sequence at record {i} in {split}.")
        sequences.append(sequence)
        annotations.append(normalize_ec(record[cfg.label_column]))
    return sequences, annotations


def is_complete_ec(ec: str) -> bool:
    return "-" not in ec


def build_label_vocabulary(train_annotations: list[list[str]]) -> list[str]:
    # Only fully specified EC numbers become prediction targets.
    labels = sorted({ec for row in train_annotations for ec in row if is_complete_ec(ec)})
    if not labels:
        raise ValueError(
            "No complete four-component EC labels found in training data. "
            "Check the annotation field and dataset schema."
        )
    return labels


def encode_annotations(
    annotations: list[list[str]], labels: list[str]
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Create multi-hot targets and loss masks.

    Complete labels are positive. For a partial annotation (e.g. 1.1.-.-),
    candidate labels sharing all specified components are masked as unknown.
    Other absent labels remain negatives under a closed-world assumption.
    """
    label_to_index = {label: i for i, label in enumerate(labels)}
    y = np.zeros((len(annotations), len(labels)), dtype=np.float32)
    mask = np.ones_like(y, dtype=np.float32)
    unseen_complete = 0

    for row_idx, row in enumerate(annotations):
        for ec in row:
            if is_complete_ec(ec):
                col = label_to_index.get(ec)
                if col is None:
                    unseen_complete += 1
                else:
                    y[row_idx, col] = 1.0
            else:
                prefix = ec.split(".")
                for col, candidate in enumerate(labels):
                    candidate_parts = candidate.split(".")
                    matches_known_components = all(
                        part == "-" or part == candidate_parts[pos]
                        for pos, part in enumerate(prefix)
                    )
                    if matches_known_components:
                        mask[row_idx, col] = 0.0

    # Explicit known positives must never be hidden by overlapping partial EC annotations.
    mask[y == 1.0] = 1.0
    return y, mask, {"unseen_complete_annotations": unseen_complete}


class ProteinDataset(Dataset):
    def __init__(self, sequences: list[str], targets: np.ndarray, masks: np.ndarray):
        self.sequences = sequences
        self.targets = torch.tensor(targets, dtype=torch.float32)
        self.masks = torch.tensor(masks, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int):
        return self.sequences[index], self.targets[index], self.masks[index]


def make_collate_fn(tokenizer, max_length: int):
    def collate(batch):
        sequences, targets, masks = zip(*batch)
        encoded = tokenizer(
            list(sequences),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
        )
        return encoded, torch.stack(targets), torch.stack(masks)
    return collate


# -----------------------------------------------------------------------------
# MODEL: FINE-TUNED ANKH BASE + CNN MULTI-LABEL HEAD
# -----------------------------------------------------------------------------

class AnkhCNNForMultiLabelEC(nn.Module):
    def __init__(self, encoder: nn.Module, num_labels: int, channels: int, dropout: float):
        super().__init__()
        self.encoder = encoder
        hidden_size = int(encoder.config.hidden_size)
        self.conv1 = nn.Conv1d(hidden_size, channels, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels * 2, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # [batch, tokens, hidden]
        x = hidden.transpose(1, 2)          # [batch, hidden, tokens]
        x = self.dropout(self.activation(self.conv1(x)))
        x = self.dropout(self.activation(self.conv2(x)))

        # Exclude padding and the first/last special tokens from pooling.
        residue_mask = attention_mask.bool().clone()
        for i in range(residue_mask.shape[0]):
            valid_positions = torch.where(residue_mask[i])[0]
            if len(valid_positions) >= 2:
                residue_mask[i, valid_positions[0]] = False
                residue_mask[i, valid_positions[-1]] = False
        residue_mask = residue_mask.unsqueeze(1)

        masked_x = x.masked_fill(~residue_mask, torch.finfo(x.dtype).min)
        max_pool = masked_x.max(dim=-1).values
        denom = residue_mask.sum(dim=-1).clamp(min=1).to(x.dtype)
        mean_pool = (x * residue_mask.to(x.dtype)).sum(dim=-1) / denom
        pooled = torch.cat([max_pool, mean_pool], dim=1)
        return self.classifier(self.dropout(pooled))


# -----------------------------------------------------------------------------
# LOSS AND METRICS
# -----------------------------------------------------------------------------

def masked_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor):
    elementwise = nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    )
    valid_count = mask.sum().clamp(min=1.0)
    return (elementwise * mask).sum() / valid_count


def expand_ec_hierarchy(ec_labels: list[str]) -> set[str]:
    """Expand complete EC numbers into their three ancestor prefixes."""
    expanded: set[str] = set()
    for ec in ec_labels:
        parts = ec.split(".")
        if len(parts) == 4 and all(part.isdigit() for part in parts):
            expanded.add(f"{parts[0]}.-.-.-")
            expanded.add(f"{parts[0]}.{parts[1]}.-.-")
            expanded.add(f"{parts[0]}.{parts[1]}.{parts[2]}.-")
            expanded.add(ec)
    return expanded


def calculate_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    labels: list[str],
    threshold: float,
) -> dict[str, float]:
    y_pred = (probabilities >= threshold).astype(np.int32)
    metrics = {
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_precision": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
    }

    ap_scores = []
    for j in range(y_true.shape[1]):
        # AP is undefined when a class has no positives or no negatives.
        if len(np.unique(y_true[:, j])) == 2:
            ap_scores.append(average_precision_score(y_true[:, j], probabilities[:, j]))
    metrics["macro_auprc"] = float(np.mean(ap_scores)) if ap_scores else float("nan")

    true_hierarchical = []
    pred_hierarchical = []
    for row_true, row_pred in zip(y_true, y_pred):
        true_ecs = [labels[i] for i in np.where(row_true == 1)[0]]
        pred_ecs = [labels[i] for i in np.where(row_pred == 1)[0]]
        true_hierarchical.append(expand_ec_hierarchy(true_ecs))
        pred_hierarchical.append(expand_ec_hierarchy(pred_ecs))

    tp = fp = fn = 0
    for truth, pred in zip(true_hierarchical, pred_hierarchical):
        tp += len(truth & pred)
        fp += len(pred - truth)
        fn += len(truth - pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    metrics["hierarchical_f1"] = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return metrics


# -----------------------------------------------------------------------------
# TRAINING AND INFERENCE
# -----------------------------------------------------------------------------

def move_batch(encoded, targets, masks, device):
    encoded = {key: value.to(device) for key, value in encoded.items()}
    return encoded, targets.to(device), masks.to(device)


def synchronize_device(device: torch.device) -> None:
    # MPS and CUDA kernels may execute asynchronously; synchronize for timing.
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def predict(model, loader, device):
    model.eval()
    all_probs, all_targets, all_masks = [], [], []
    synchronize_device(device)
    start_time = time.perf_counter()
    sequence_count = 0
    with torch.inference_mode():
        for encoded, targets, masks in loader:
            encoded, targets, masks = move_batch(encoded, targets, masks, device)
            logits = model(**encoded)
            probs = torch.sigmoid(logits)
            all_probs.append(probs.float().cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            all_masks.append(masks.cpu().numpy())
            sequence_count += targets.shape[0]
    synchronize_device(device)
    elapsed = time.perf_counter() - start_time
    return (
        np.concatenate(all_probs),
        np.concatenate(all_targets),
        np.concatenate(all_masks),
        elapsed / max(sequence_count, 1),
    )


def train_one_epoch(model, loader, optimizer, scheduler, device, cfg: Config):
    model.train()
    # A frozen feature encoder must stay in eval mode so dropout does not make
    # the supposedly fixed Ankh representations stochastic between batches.
    if all(not parameter.requires_grad for parameter in model.encoder.parameters()):
        model.encoder.eval()
    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    for step, (encoded, targets, masks) in enumerate(loader, start=1):
        encoded, targets, masks = move_batch(encoded, targets, masks, device)
        logits = model(**encoded)
        loss = masked_bce_with_logits(logits, targets, masks)
        (loss / cfg.gradient_accumulation_steps).backward()

        if step % cfg.gradient_accumulation_steps == 0 or step == len(loader):
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.detach().cpu())

        if step % 25 == 0 or step == len(loader):
            print(f"    batch {step}/{len(loader)} | loss={float(loss.detach().cpu()):.5f}")
    return total_loss / max(len(loader), 1)


def save_checkpoint(path: Path, model, labels, cfg: Config, epoch: int, metrics: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "labels": labels,
            "config": asdict(cfg),
            "epoch": epoch,
            "validation_metrics": metrics,
        },
        path,
    )


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--valid", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--sequence-column", default=CFG.sequence_column)
    parser.add_argument("--label-column", default=CFG.label_column)
    parser.add_argument("--output-dir", default=CFG.output_dir)
    parser.add_argument("--epochs", type=int, default=CFG.epochs)
    parser.add_argument("--max-length", type=int, default=CFG.max_length)
    parser.add_argument("--batch-size", type=int, default=CFG.batch_size)
    parser.add_argument("--model-name", default=CFG.model_name)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-valid-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = CFG
    cfg.sequence_column = args.sequence_column
    cfg.label_column = args.label_column
    cfg.output_dir = args.output_dir
    cfg.epochs = args.epochs
    cfg.max_length = args.max_length
    cfg.batch_size = args.batch_size
    cfg.max_train_samples = args.max_train_samples
    cfg.max_valid_samples = args.max_valid_samples
    cfg.max_test_samples = args.max_test_samples
    cfg.model_name = args.model_name
    cfg.freeze_encoder = args.freeze_encoder
    cfg.gradient_checkpointing = not args.no_gradient_checkpointing

    set_seed(cfg.seed)
    device = select_device()
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints").mkdir(exist_ok=True)
    (output_dir / "results").mkdir(exist_ok=True)

    print("=" * 76)
    print("RSI-ENZYME | ANKH BASE + CNN | MULTI-LABEL EC CLASSIFICATION")
    print("=" * 76)
    print(f"Device: {device} | Platform: {platform.platform()}")
    print(f"Model: {cfg.model_name}")
    print(f"MPS available: {torch.backends.mps.is_available()}")
    print(f"Batch size: {cfg.batch_size} | Gradient accumulation: {cfg.gradient_accumulation_steps}")
    print(f"Max sequence length: {cfg.max_length} | Epochs: {cfg.epochs}")

    # Load and validate data.
    train_records = load_records(args.train)
    valid_records = load_records(args.valid)
    test_records = load_records(args.test)
    if args.max_train_samples:
        train_records = train_records[:args.max_train_samples]
    if args.max_valid_samples:
        valid_records = valid_records[:args.max_valid_samples]
    if args.max_test_samples:
        test_records = test_records[:args.max_test_samples]

    train_sequences, train_annotations = validate_and_extract(train_records, cfg, "train")
    valid_sequences, valid_annotations = validate_and_extract(valid_records, cfg, "validation")
    test_sequences, test_annotations = validate_and_extract(test_records, cfg, "test")

    labels = build_label_vocabulary(train_annotations)
    y_train, m_train, train_info = encode_annotations(train_annotations, labels)
    y_valid, m_valid, valid_info = encode_annotations(valid_annotations, labels)
    y_test, m_test, test_info = encode_annotations(test_annotations, labels)

    print("\nDataset summary")
    print(f"Train: {len(train_sequences):,} | Validation: {len(valid_sequences):,} | Test: {len(test_sequences):,}")
    print(f"Unique complete EC labels in training: {len(labels):,}")
    print(f"Positive training assignments: {int(y_train.sum()):,}")
    print(f"Masked unknown targets: train={int((m_train == 0).sum()):,}, valid={int((m_valid == 0).sum()):,}, test={int((m_test == 0).sum()):,}")
    print(f"Complete EC labels unseen from training: valid={valid_info['unseen_complete_annotations']}, test={test_info['unseen_complete_annotations']}")
    print("Training label frequencies (top 15):")
    print(pd.Series(y_train.sum(axis=0), index=labels).sort_values(ascending=False).head(15).to_string())

    # Load Ankh Base.
    print("\nLoading Ankh Base tokenizer and encoder...")
    #tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    #encoder = AutoModel.from_pretrained(cfg.model_name, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(
    cfg.model_name,
    trust_remote_code=True,
    )

    encoder = T5EncoderModel.from_pretrained(
        cfg.model_name,
        trust_remote_code=True,
    )
    print("Encoder architecture:", encoder.__class__.__name__)
    print("Encoder hidden size:", encoder.config.hidden_size)
    if cfg.gradient_checkpointing and not cfg.freeze_encoder:
        try:
            encoder.gradient_checkpointing_enable()
            print("Gradient checkpointing enabled.")
        except Exception as exc:
            print(f"Gradient checkpointing unavailable: {exc}")
    if cfg.freeze_encoder:
        for parameter in encoder.parameters():
            parameter.requires_grad = False
        print("WARNING: encoder frozen; this is a frozen-feature baseline, not encoder fine-tuning.")

    model = AnkhCNNForMultiLabelEC(
        encoder=encoder,
        num_labels=len(labels),
        channels=cfg.cnn_channels,
        dropout=cfg.dropout,
    ).to(device)

    collate_fn = make_collate_fn(tokenizer, cfg.max_length)
    train_loader = DataLoader(
        ProteinDataset(train_sequences, y_train, m_train),
        batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
        collate_fn=collate_fn,
    )
    valid_loader = DataLoader(
        ProteinDataset(valid_sequences, y_valid, m_valid),
        batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        ProteinDataset(test_sequences, y_test, m_test),
        batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
        collate_fn=collate_fn,
    )

    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = [p for name, p in model.named_parameters() if not name.startswith("encoder.") and p.requires_grad]
    parameter_groups = []
    if encoder_params:
        parameter_groups.append({"params": encoder_params, "lr": cfg.encoder_learning_rate})
    parameter_groups.append({"params": head_params, "lr": cfg.head_learning_rate})
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=cfg.weight_decay)

    total_optimizer_steps = max(1, (len(train_loader) * cfg.epochs) // cfg.gradient_accumulation_steps)
    warmup_steps = int(total_optimizer_steps * cfg.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_optimizer_steps
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_f1 = -float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    training_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        epoch_start = time.perf_counter()
        print(f"\nEpoch {epoch}/{cfg.epochs}")
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device, cfg)
        val_probs, val_targets, val_masks, val_latency = predict(model, valid_loader, device)

        # Evaluate both predefined validation populations independently.
        val_a_masks, val_b_masks, val_a_rows, val_b_rows = build_validation_benchmark_masks(
            valid_annotations, labels, val_masks
        )
        benchmark_a_metrics = calculate_masked_metrics(
            val_targets, val_probs, val_a_masks, labels, cfg.threshold
        )
        benchmark_b_metrics = calculate_masked_metrics(
            val_targets, val_probs, val_b_masks, labels, cfg.threshold
        )
        val_metrics = benchmark_a_metrics
        epoch_seconds = time.perf_counter() - epoch_start
        print(
            f"  train_loss={train_loss:.5f} | "
            f"A_macro_f1_evaluable={benchmark_a_metrics['macro_f1_evaluable']:.4f} | "
            f"A_micro_f1={benchmark_a_metrics['micro_f1']:.4f} | "
            f"B_macro_f1_evaluable={benchmark_b_metrics['macro_f1_evaluable']:.4f} | "
            f"B_micro_f1={benchmark_b_metrics['micro_f1']:.4f} | "
            f"A_rows={int(val_a_rows.sum())} B_rows={int(val_b_rows.sum())} | "
            f"epoch={epoch_seconds:.1f}s"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"benchmark_a_{k}": v for k, v in benchmark_a_metrics.items()},
            **{f"benchmark_b_{k}": v for k, v in benchmark_b_metrics.items()},
            "benchmark_a_rows": int(val_a_rows.sum()),
            "benchmark_b_rows": int(val_b_rows.sum()),
            "epoch_seconds": epoch_seconds,
        })
        selection_score = benchmark_a_metrics["macro_f1_evaluable"]
        if not np.isfinite(selection_score):
            selection_score = -1.0
        if selection_score > best_val_f1:
            best_val_f1 = selection_score
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(output_dir / "checkpoints" / "best_model.pt", model, labels, cfg, epoch, val_metrics)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.patience:
                print(f"Early stopping after {cfg.patience} epochs without validation Macro-F1 improvement.")
                break

    total_training_seconds = time.perf_counter() - training_start
    print(f"\nTraining completed in {total_training_seconds / 60:.2f} minutes. Best epoch: {best_epoch}.")

    # Reload best checkpoint before final test evaluation.
    checkpoint = torch.load(output_dir / "checkpoints" / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_probs, test_targets, test_masks, test_latency = predict(model, test_loader, device)
    test_eval_masks = test_masks.copy()
    test_metrics = calculate_masked_metrics(test_targets, test_probs, test_eval_masks, labels, cfg.threshold)
    # Recompute both validation benchmark scores from the restored best checkpoint.
    val_probs_best, val_targets_best, val_masks_best, _ = predict(model, valid_loader, device)
    val_a_masks, val_b_masks, val_a_rows, val_b_rows = build_validation_benchmark_masks(
        valid_annotations, labels, val_masks_best
    )
    benchmark_a_metrics = calculate_masked_metrics(
        val_targets_best, val_probs_best, val_a_masks, labels, cfg.threshold
    )
    benchmark_b_metrics = calculate_masked_metrics(
        val_targets_best, val_probs_best, val_b_masks, labels, cfg.threshold
    )

    print("\nBEST CHECKPOINT VALIDATION BENCHMARKS")
    print(f"Benchmark A rows: {int(val_a_rows.sum())}")
    for name, value in benchmark_a_metrics.items():
        print(f"A/{name}: {value}")
    print(f"Benchmark B rows: {int(val_b_rows.sum())}")
    for name, value in benchmark_b_metrics.items():
        print(f"B/{name}: {value}")

    print("\nLOCKED TEST RESULTS")
    for name, value in test_metrics.items():
        print(f"{name}: {value:.5f}")
    print(f"Mean inference latency: {test_latency * 1000:.2f} ms/protein (batch size 1)")
    print(f"Peak/current accelerator memory (best effort): {device_memory_gb(device)} GB")

    # Save artifacts.
    with (output_dir / "labels.json").open("w", encoding="utf-8") as handle:
        json.dump(labels, handle, indent=2)
    with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(asdict(cfg), handle, indent=2)
    pd.DataFrame(history).to_csv(output_dir / "results" / "training_history.csv", index=False)
    summary = {
        "device": str(device),
        "platform": platform.platform(),
        "model_name": cfg.model_name,
        "train_sequences": len(train_sequences),
        "validation_sequences": len(valid_sequences),
        "test_sequences": len(test_sequences),
        "num_ec_labels": len(labels),
        "best_epoch": best_epoch,
        "training_seconds": total_training_seconds,
        "test_inference_latency_ms_per_protein": test_latency * 1000,
        "accelerator_memory_gb_best_effort": device_memory_gb(device),
        "test_metrics": test_metrics,
        "validation_benchmarks": {
            "benchmark_a_rows": int(val_a_rows.sum()),
            "benchmark_b_rows": int(val_b_rows.sum()),
            "benchmark_a_metrics": benchmark_a_metrics,
            "benchmark_b_metrics": benchmark_b_metrics,
            "checkpoint_selection_metric": "benchmark_a_macro_f1_evaluable",
        },
        "annotation_info": {"train": train_info, "validation": valid_info, "test": test_info},
        "important_assumption": "Absent EC labels are treated as negative except candidates masked by explicit partial EC annotations.",
    }
    with (output_dir / "results" / "test_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"\nArtifacts saved under: {output_dir.resolve()}")
    print("Best checkpoint: checkpoints/best_model.pt")
    print("Label vocabulary: labels.json")
    print("Test summary: results/test_summary.json")


def build_validation_benchmark_masks(annotations, labels, base_mask):
    """Create strict Benchmark A and broad Benchmark B masks.

    A: at least one known complete EC and no unseen complete EC annotations.
    B: at least one known complete EC; unseen complete labels remain unscored.
    Partial-annotation masks are retained from the base mask.
    """
    known_labels = set(labels)
    a_rows = np.zeros(len(annotations), dtype=bool)
    b_rows = np.zeros(len(annotations), dtype=bool)
    for i, row in enumerate(annotations):
        complete = {ec for ec in row if is_complete_ec(ec)}
        known = complete & known_labels
        unseen = complete - known_labels
        b_rows[i] = bool(known)
        a_rows[i] = bool(known) and not unseen
    if np.any(a_rows & ~b_rows):
        raise AssertionError("Benchmark A must be a subset of Benchmark B.")
    val_a_masks = np.asarray(base_mask, dtype=np.float32).copy()
    val_b_masks = np.asarray(base_mask, dtype=np.float32).copy()
    val_a_masks[~a_rows, :] = 0.0
    val_b_masks[~b_rows, :] = 0.0
    return val_a_masks, val_b_masks, a_rows, b_rows


def calculate_masked_metrics(y_true, probabilities, masks, labels, threshold):
    """Masked multi-label metrics with macro F1 over evaluable classes only."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    known = np.asarray(masks).astype(bool)
    y_pred = (probabilities >= threshold).astype(np.int32)
    if y_true.shape != probabilities.shape or y_true.shape != known.shape:
        raise ValueError("Targets, probabilities, and masks must have identical shapes.")

    tp = int(((y_true == 1) & (y_pred == 1) & known).sum())
    fp = int(((y_true == 0) & (y_pred == 1) & known).sum())
    fn = int(((y_true == 1) & (y_pred == 0) & known).sum())
    micro_precision = tp / (tp + fp) if tp + fp else 0.0
    micro_recall = tp / (tp + fn) if tp + fn else 0.0
    micro_f1 = (2 * micro_precision * micro_recall / (micro_precision + micro_recall)
                if micro_precision + micro_recall else 0.0)

    class_f1, ap_scores = [], []
    observed_classes = 0
    evaluable_classes = 0
    for j in range(y_true.shape[1]):
        valid = known[:, j]
        if not valid.any():
            continue
        observed_classes += 1
        truth_j = y_true[valid, j]
        pred_j = y_pred[valid, j]
        if len(np.unique(truth_j)) < 2:
            continue
        evaluable_classes += 1
        class_f1.append(f1_score(truth_j, pred_j, zero_division=0))
        ap_scores.append(average_precision_score(truth_j, probabilities[valid, j]))

    hierarchical_tp = hierarchical_fp = hierarchical_fn = 0
    for i in range(len(y_true)):
        known_positive_labels = [labels[j] for j in range(len(labels))
                                 if known[i, j] and y_true[i, j] == 1]
        known_indices = np.where(known[i])[0]
        predicted_labels = [labels[j] for j in known_indices if y_pred[i, j] == 1]
        true_set = expand_ec_hierarchy(known_positive_labels)
        pred_set = expand_ec_hierarchy(predicted_labels)
        hierarchical_tp += len(true_set & pred_set)
        hierarchical_fp += len(pred_set - true_set)
        hierarchical_fn += len(true_set - pred_set)
    hp = hierarchical_tp / (hierarchical_tp + hierarchical_fp) if hierarchical_tp + hierarchical_fp else 0.0
    hr = hierarchical_tp / (hierarchical_tp + hierarchical_fn) if hierarchical_tp + hierarchical_fn else 0.0
    hierarchical_f1 = 2 * hp * hr / (hp + hr) if hp + hr else 0.0
    macro_f1 = float(np.mean(class_f1)) if class_f1 else float("nan")
    macro_auprc = float(np.mean(ap_scores)) if ap_scores else float("nan")
    return {
        "macro_f1": macro_f1,
        "macro_f1_evaluable": macro_f1,
        "micro_f1": float(micro_f1),
        "micro_precision": float(micro_precision),
        "micro_recall": float(micro_recall),
        "macro_auprc": macro_auprc,
        "hierarchical_f1": float(hierarchical_f1),
        "num_observed_classes": int(observed_classes),
        "num_evaluable_classes": int(evaluable_classes),
        "known_target_entries": int(known.sum()),
    }


if __name__ == "__main__":
    main()
