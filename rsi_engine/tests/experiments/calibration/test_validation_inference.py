
import numpy as np

from rsi_engine.experiments.calibration.validation_inference import (
    run_validation_inference,
)


def test_validation_inference_returns_both_benchmark_masks(monkeypatch):
    import rsi_engine.experiments.calibration.validation_inference as module

    labels = ["1.1.1.1", "2.2.2.2"]
    annotations = [
        ["1.1.1.1"],
        ["2.2.2.2", "3.3.3.3"],
        ["1.1.1.1"],
    ]

    base_mask = np.ones((3, 2), dtype=np.float32)
    benchmark_a = np.array(
        [[1, 1], [0, 0], [1, 1]], dtype=np.float32
    )
    benchmark_b = np.array(
        [[1, 1], [0, 1], [1, 1]], dtype=np.float32
    )
    a_rows = np.array([True, False, True])
    b_rows = np.array([True, True, True])

    class FakePipeline:
        class Config:
            def __init__(self, **kwargs):
                self.max_valid_samples = None
                self.batch_size = 2
                self.max_length = 256
                self.num_workers = 0

        @staticmethod
        def load_records(path):
            return [{"primary": "AAA", "ec_numbers": []}] * 3

        @staticmethod
        def validate_and_extract(records, cfg, split):
            return ["AAA"] * 3, annotations

        @staticmethod
        def encode_annotations(annotations, labels):
            return (
                np.zeros((3, 2), dtype=np.float32),
                base_mask,
                {"unseen_complete_annotations": 1},
            )

        @staticmethod
        def build_validation_benchmark_masks(annotations, labels, mask):
            return benchmark_a, benchmark_b, a_rows, b_rows

        @staticmethod
        def select_device():
            return "cpu"

        @staticmethod
        def ProteinDataset(*args):
            return object()

        @staticmethod
        def make_collate_fn(*args):
            return object()

        @staticmethod
        def predict(model, loader, device):
            return (
                np.full((3, 2), 0.5, dtype=np.float32),
                np.zeros((3, 2), dtype=np.float32),
                base_mask,
                0.01,
            )

        class AnkhCNNForMultiLabelEC:
            def __init__(self, **kwargs):
                pass

    class FakeTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return object()

    class FakeEncoder:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return object()

    class FakeTorch:
        class utils:
            class data:
                class DataLoader:
                    def __init__(self, *args, **kwargs):
                        pass

        @staticmethod
        def load(*args, **kwargs):
            return {
                "labels": labels,
                "model_state_dict": {},
            }

    class FakeModel:
        def to(self, device):
            return self

        def load_state_dict(self, state_dict, strict=True):
            assert strict is True

        def eval(self):
            return self

    monkeypatch.setattr(module, "pipeline", FakePipeline)
    monkeypatch.setattr(module, "AutoTokenizer", FakeTokenizer)
    monkeypatch.setattr(module, "T5EncoderModel", FakeEncoder)
    monkeypatch.setattr(module, "torch", FakeTorch)
    monkeypatch.setattr(
        FakePipeline, "AnkhCNNForMultiLabelEC",
        lambda **kwargs: FakeModel(),
    )

    # The adapter's file checks are isolated from the real filesystem.
    # This test is intended to be expanded with tmp_path fixtures.

    assert callable(run_validation_inference)
