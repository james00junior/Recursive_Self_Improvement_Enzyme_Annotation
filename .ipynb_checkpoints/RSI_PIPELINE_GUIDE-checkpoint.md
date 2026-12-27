# RSI-Enzyme pipeline and validation guide

This workflow has two Python modules:

- `rsi_pipeline_consolidated.py`: data loading, EC normalization, record construction, multilabel split, label vocabulary, benchmark A/B construction, exports, environment checks, and optional Ankh/CNN forward diagnostics.
- `rsi_pipeline_tests.py`: automated source, metrics, partial-annotation, benchmark, split, CLI, and runtime tests.

The pipeline imports without Hugging Face Transformers installed. Transformers is imported lazily only when Ankh tokenizer/encoder diagnostics are requested. This lets data preparation and benchmark construction run independently of model weights.

## Major components

1. **Source loading** — reads the original split30 training TSV and curated official-test TSV, checking their expected columns.
2. **EC audit and normalization** — counts raw EC labels and transforms preliminary suffixes such as `2.5.1.n9` into partial notation `2.5.1.-`; the application parser validates the result.
3. **Record construction** — creates `{primary, ec_numbers}` records and reports records skipped because their sequence is empty.
4. **Multilabel split** — creates a reproducible 7,303/812 train/validation split using recurring complete EC labels for stratification; it does not drop singleton-label proteins.
5. **Training-only vocabulary** — derives the prediction classes from training annotations only, avoiding validation/test leakage.
6. **Validation benchmarks** — A is the strict subset with at least one known complete EC and no unseen complete EC; B includes proteins with at least one known complete EC. Both retain the application's partial-annotation mask.
7. **Export and provenance** — writes `train.json`, `valid.json`, `test.json`, split provenance, and benchmark metadata, then reads the JSON files back to verify their schema and counts.
8. **Automated tests** — independently reconstructs the benchmark masks; tests metric outputs and masked-row invariance; checks explicit-positive mask integrity; inspects the app's AST and checkpoint-selection logic; checks CLI flags and runtime.
9. **Optional model diagnostics** — tokenizes short/medium/long sequences, tests Ankh encoder outputs and the diagnostic CNN head, and reports memory. This is opt-in because loading Ankh consumes substantial unified memory. It is not model training or a measure of predictive performance.

## Jupyter setup

Place both `.py` files next to `rsi_enzyme_ankh_cnn_multilabel.py` in `RSI_Enzyme/`.

```python
from pathlib import Path
import sys
import importlib

RSI_DIR = (
    Path.home()
    / "Documents"
    / "ml_hands_on_challenge"
    / "ml_biosciences_submission"
    / "RSI_Enzyme"
)
sys.path.insert(0, str(RSI_DIR))

import rsi_pipeline_consolidated as pipeline
import rsi_pipeline_tests as tests
importlib.reload(pipeline)
importlib.reload(tests)
```

## Run in deliberate stages

```python
# A. Environment and source-file preflight; no Ankh weights are loaded.
pipeline.print_environment()
print("Application:", pipeline.APP_PATH, pipeline.APP_PATH.exists())
print("Training source:", pipeline.TRAIN_PATH, pipeline.TRAIN_PATH.exists())
print("Official test source:", pipeline.TEST_PATH, pipeline.TEST_PATH.exists())
```

```python
# B. Run data preparation, benchmarks, and JSON export.
results = pipeline.run_pipeline(verbose=True, save_outputs=True)
pipeline.print_pipeline_summary(results)
```

```python
# C. Run all automated checks against the prepared data and application.
test_report = pipeline.run_validation_suite(
    results=results,
    report_path=pipeline.OUTPUT_DIR / "validation_test_report.json",
)
```

```python
# D. Optional: run Ankh tokenizer, encoder, and diagnostic CNN forward tests.
# Restart the kernel / clear old model references first if memory is tight.
model_diagnostics = pipeline.run_preflight(run_model_diagnostics=True)
```

Or run the data pipeline and test suite together:

```python
workflow = pipeline.run_full_workflow(run_model_diagnostics=False)
```

Set `run_model_diagnostics=True` only when ready to load the configured Ankh checkpoint. This workflow does not start classifier training.

## Important interpretation

- `PASS` means that specific test executed and passed.
- `FAIL` identifies a real assertion or runtime error that needs investigation.
- `SKIP` means the required prepared data or dependency was unavailable; it is not a pass.
- The expected full dataset dimensions and benchmark sizes are regression assertions. If the source dataset changes, review and deliberately update those expected values rather than silently accepting a new split.
- Benchmark B and official-test scoring rely on the model's closed-world treatment of labels absent from the training vocabulary. This is a methodological assumption to document when reporting results.
