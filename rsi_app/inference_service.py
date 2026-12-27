
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, T5EncoderModel

from rsi_enzyme_ankh_cnn_multilabel import AnkhCNNForMultiLabelEC


class EnzymeInferenceService:
    """Loads and runs the saved Ankh + CNN enzyme classification model."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        batch_size: int = 64,
    ):
        project_root = Path(__file__).resolve().parents[1]

        if model_dir is None:
            model_dir = (
                project_root
                / "outputs"
                / "ankh_base_cnn_frozen_baseline"
            )

        self.model_dir = Path(model_dir)
        self.checkpoint_path = (
            self.model_dir / "checkpoints" / "best_model.pt"
        )

        if batch_size < 1:
            raise ValueError("Batch size must be at least 1.")

        self.batch_size = batch_size
        self.device = self._select_device()

        self.tokenizer = None
        self.model = None
        self.labels: list[str] = []
        self.config: dict[str, Any] = {}

        self.is_loaded = False

    @staticmethod
    def _select_device() -> torch.device:
        if torch.backends.mps.is_available():
            return torch.device("mps")

        if torch.cuda.is_available():
            return torch.device("cuda")

        return torch.device("cpu")

    def load_model(self) -> None:
        """Load the tokenizer, encoder, model architecture and checkpoint."""

        if self.is_loaded:
            return

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found: {self.checkpoint_path}"
            )

        print(f"Loading enzyme model on {self.device}...")

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        self.config = checkpoint["config"]
        self.labels = checkpoint["labels"]

        if not self.labels:
            raise ValueError("The checkpoint contains no EC labels.")

        model_name = self.config["model_name"]
        max_length = int(self.config["max_length"])
        channels = int(self.config["cnn_channels"])
        dropout = float(self.config["dropout"])

        print(f"Loading tokenizer: {model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
        )

        print(f"Loading encoder: {model_name}")

        encoder = T5EncoderModel.from_pretrained(
            model_name,
            trust_remote_code=True,
        )

        self.model = AnkhCNNForMultiLabelEC(
            encoder=encoder,
            num_labels=len(self.labels),
            channels=channels,
            dropout=dropout,
        )

        self.model.load_state_dict(checkpoint["model_state_dict"])

        del checkpoint

        self.model.to(self.device)
        self.model.eval()

        self.max_length = max_length
        self.threshold = float(self.config.get("threshold", 0.5))

        self.is_loaded = True

        print("Enzyme model loaded successfully.")
        print(f"EC labels: {len(self.labels):,}")
        print(f"Maximum sequence length: {self.max_length}")
        print(f"Classification threshold: {self.threshold}")
        print(f"Initial inference batch size: {self.batch_size}")

    @staticmethod
    def _is_memory_error(exc: RuntimeError) -> bool:
        """Identify errors that may be resolved by reducing batch size."""

        message = str(exc).lower()

        memory_indicators = (
            "out of memory",
            "invalid buffer size",
            "allocation failed",
            "not enough memory",
            "mps backend",
            "failed to allocate",
        )

        return any(
            indicator in message
            for indicator in memory_indicators
        )

    def _clear_device_cache(self) -> None:
        """Release cached accelerator memory where supported."""

        if self.device.type == "mps":
            if hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()

        elif self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _predict_batch(
        self,
        sequences: list[str],
        threshold: float,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Run inference on one batch of sequences."""

        encoded = self.tokenizer(
            sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=True,
        )

        encoded = {
            key: value.to(self.device)
            for key, value in encoded.items()
        }

        with torch.inference_mode():
            logits = self.model(**encoded)
            probabilities = torch.sigmoid(logits).float().cpu().numpy()

        batch_results = []

        for sequence, sequence_probabilities in zip(
            sequences, probabilities
        ):
            ranked_indices = sequence_probabilities.argsort()[::-1]

            predictions = []

            for label_index in ranked_indices:
                probability = float(
                    sequence_probabilities[label_index]
                )

                if probability < threshold:
                    break

                predictions.append({
                    "ec_number": self.labels[int(label_index)],
                    "probability": probability,
                })

                if len(predictions) >= top_k:
                    break

            batch_results.append({
                "sequence": sequence,
                "sequence_length": len(sequence),
                "predictions": predictions,
            })

        del encoded
        del logits
        del probabilities

        return batch_results

    def predict_sequences(
        self,
        sequences: list[str],
        threshold: float | None = None,
        top_k: int = 10,
        batch_size: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Predict EC labels using memory-aware mini-batch inference.

        Starts with the configured batch size and automatically reduces
        it when a memory allocation error occurs.
        """

        if not sequences:
            raise ValueError("No protein sequences were provided.")

        self.load_model()

        if threshold is None:
            threshold = self.threshold

        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Threshold must be between 0 and 1.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if batch_size is None:
            batch_size = self.batch_size

        if batch_size < 1:
            raise ValueError("Batch size must be at least 1.")

        cleaned_sequences = []

        for index, sequence in enumerate(sequences):
            if not isinstance(sequence, str) or not sequence.strip():
                raise ValueError(
                    f"Sequence {index + 1} is empty or invalid."
                )

            cleaned_sequence = "".join(sequence.split()).upper()

            if not cleaned_sequence:
                raise ValueError(
                    f"Sequence {index + 1} is empty."
                )

            cleaned_sequences.append(cleaned_sequence)

        results = []
        total_sequences = len(cleaned_sequences)

        current_batch_size = batch_size
        start_index = 0

        print(
            f"Starting inference for {total_sequences:,} sequences "
            f"with batch size {current_batch_size}."
        )

        while start_index < total_sequences:

            end_index = min(
                start_index + current_batch_size,
                total_sequences,
            )

            current_batch = cleaned_sequences[start_index:end_index]

            print(
                f"Predicting sequences {start_index + 1:,}-"
                f"{end_index:,} of {total_sequences:,} "
                f"(batch size: {current_batch_size})..."
            )

            try:
                batch_results = self._predict_batch(
                    current_batch,
                    threshold,
                    top_k,
                )

                results.extend(batch_results)

                start_index = end_index

            except RuntimeError as exc:

                if not self._is_memory_error(exc):
                    raise

                self._clear_device_cache()

                if current_batch_size == 1:
                    raise RuntimeError(
                        "Inference failed even with a batch size of 1. "
                        "The sequence or model may exceed available memory."
                    ) from exc

                previous_batch_size = current_batch_size
                current_batch_size = max(1, current_batch_size // 2)

                print(
                    f"Memory allocation failed with batch size "
                    f"{previous_batch_size}. Retrying with "
                    f"batch size {current_batch_size}."
                )

        print(
            f"Completed predictions for {total_sequences:,} sequences."
        )

        return results
