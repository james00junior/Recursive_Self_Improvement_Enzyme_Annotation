# RSI-Enzyme Annotation
## Recursive Self-Improvement for Enzyme Annotation

**Project:** RSI-Enzyme Annotation  
**Phase 1:** Application Foundation — Completed  
**Phase 2:** Recursive Self-Improvement Engine — Active implementation  
**Current focus:** Controlled integration and the first real validation-only threshold-calibration experiment  
**Primary domain:** Protein sequence analysis and enzyme function prediction

---

## 1. Project Overview

RSI-Enzyme Annotation is a research-oriented machine learning system designed to predict enzyme function from protein sequences using Enzyme Commission (EC) classifications.

The project has a broader objective than conventional enzyme annotation. It aims to develop a **Recursive Self-Improvement (RSI) system** capable of examining its own scientific and computational workflows, identifying weaknesses, formulating hypotheses, conducting controlled experiments, evaluating outcomes, and incorporating validated improvements.

Enzyme annotation provides the initial research domain and experimental environment in which this capability will be developed.

The long-term objective is to create a system that can progressively improve its own predictive capabilities through evidence-driven research and experimentation.

## 2. Project Objectives

The project has the following primary objectives:

1. Develop a functional enzyme annotation system based on protein sequence representations.
2. Establish a reproducible baseline for multi-label EC-number prediction.
3. Develop mechanisms for inspecting and evaluating the scientific validity of the existing workflow.
4. Enable identification of potential weaknesses in data, representations, model architectures, training procedures, and evaluation.
5. Enable hypothesis generation and controlled experiment design.
6. Execute experiments within available hardware and computational constraints.
7. Independently verify experimental outcomes before accepting improvements.
8. Preserve experiment provenance, model versions, configurations, and evaluation results.
9. Develop a recursive research loop in which validated findings inform subsequent improvement cycles.

---

# Phase 1 — Application Foundation and Baseline Predictive System

**Status: Completed**

## 3. Phase 1 Overview

Phase 1 focused on establishing the computational and application infrastructure required to support enzyme annotation and subsequent recursive self-improvement.

The objective was to build a working desktop application capable of loading datasets, accessing trained models, performing enzyme predictions, inspecting experiments, and managing application configuration.

This phase established the baseline infrastructure upon which the RSI engine will be developed.

## 4. Desktop Application

A native desktop application was implemented using **Python and PySide6**.

The application provides the following functionality.

### 4.1 Dashboard

Provides the main application entry point and navigation between the available modules.

### 4.2 Dataset Management

Supports loading and inspecting enzyme datasets through the existing dataset I/O implementation.

The interface displays dataset summaries, relevant metadata, warnings, and sample records.

### 4.3 Enzyme Annotation

Provides an interface for submitting protein sequences for EC-number prediction.

Supported input methods include:

- Individual protein sequences entered directly into the application.
- FASTA file uploads containing multiple protein sequences.

Inference runs in a background thread, allowing the interface to remain responsive.

Prediction progress, elapsed time, processing speed, and estimated completion time are displayed.

### 4.4 Model Management

Provides access to registered model information, including model metadata, configuration, and checkpoint information.

Model inspection does not require loading large model checkpoints unnecessarily.

### 4.5 Experiment Inspection

Provides access to existing experiment records and associated results, including:

- Training history.
- Validation information.
- Test metrics.
- Benchmark results.
- Model configuration and experiment metadata.

### 4.6 Application Settings

The settings module supports configuration of:

- Prediction confidence threshold.
- Maximum number of predictions (top-K).
- Inference batch size.
- Application theme.
- Default launch page.

The inference device is selected automatically.

### 4.7 Hardware Support

The application supports automatic device selection according to available hardware:

1. Apple Metal Performance Shaders (MPS).
2. NVIDIA CUDA, where available.
3. CPU fallback.

The current development environment uses an Apple M2 Pro system with 16 GB unified memory.

The implementation also supports automatic inference batch-size reduction when memory limitations are encountered.

## 5. Baseline Predictive System

The initial predictive implementation uses an Ankh-based protein representation combined with a convolutional neural network (CNN) for multi-label enzyme classification.

The existing baseline model is stored at:

```text
outputs/ankh_base_cnn_frozen_baseline/
```

The experiment directory contains the trained checkpoint, configuration, label information, training history, test summary, and experiment record.

The baseline provides a reference point against which future candidate models and experimental improvements can be evaluated.

**Important:** The baseline is an initial experimental reference, not a claim of production-level predictive performance. Its limitations are expected to guide subsequent scientific investigation.

## 6. Phase 1 Deliverables

The following components have been established:

- Native PySide6 desktop application.
- Dataset loading and inspection.
- Individual and batch FASTA annotation.
- Background inference execution.
- Prediction progress reporting.
- Model registry and metadata inspection.
- Experiment history and evaluation inspection.
- Persistent application settings.
- Automatic hardware selection.
- Memory-aware inference execution.
- Existing trained baseline model and experiment artefacts.

Phase 1 establishes the application infrastructure and baseline predictive capability. It does not yet implement autonomous recursive self-improvement.

---

# Phase 2 — Recursive Self-Improvement Engine

**Status: Active implementation.** Inspection, planning, authorization, execution-dispatch, result-management, comparison, and validation-only threshold-calibration foundations are present. The complete experiment-to-verification feedback loop is not yet operational.

Phase 2 develops the RSI engine around the existing annotation application and frozen Ankh baseline. Its intended loop is to inspect the system, identify evidence-backed weaknesses, formulate hypotheses, specify and authorize experiments, execute trusted handlers, assess results, independently verify claims, and use verified findings to guide subsequent research.

The implementation deliberately separates research planning and authorization from execution. A proposal is not authorization, and successful execution is not automatically evidence of scientific improvement.

## 7. Phase 2 architecture and current implementation

The current implementation is organized into the following connected stages:

```mermaid
flowchart TD
    A[Existing Phase 1 application and baseline] --> B[System inventory and baseline inspection]
    B --> C[Evidence inspection and scientific audit]
    C --> D[Research controller and experiment design]
    D --> E[Formal experiment specification]
    E --> F[Resource preflight and explicit authorization]
    F --> G[Trusted experiment runner]
    G --> H[Registered experiment handler]
    H --> I[Isolated validation inference worker]
    I --> J[Threshold calibration and assessment]
    J --> K[Benchmark A primary strategy selection]
    K --> L[Final benchmark-specific threshold refit]
    L --> M[Structured execution result]
    M --> N[Result storage, validation and comparison]
    N --> O[Independent scientific verification]
    O --> P[Verified evidence informs subsequent research]
    P --> D
    Q[Fine-tuning experiment handler] -. Future experiment .-> G
    R[Desktop RSI workflow integration] -. Pending integration .-> D
```

### 7.1 Inspection and research reporting — implemented

Located in `rsi_engine/inspection/`:

| Component | Responsibility |
|---|---|
| `system_inventory.py` | Inventories project resources, files, directories, and output candidates. |
| `baseline_inspector.py` | Inspects baseline configuration, model metadata, labels, training history, and artifacts. |
| `evidence_inspector.py` | Examines saved metrics, training history, configuration consistency, and experimental evidence. |
| `scientific_auditor.py` | Produces structured scientific findings and identifies evidence limitations. |

`rsi_engine/orchestration/research_controller.py` coordinates these components through `build_research_report()`. The inspection/reporting path is read-only: it does not train models, load checkpoint weights, or modify project files. The controller also exposes research-design functionality connecting inspection findings to experiment proposals and specification validation.

An audit finding is not automatically proof that a model is invalid. Findings may require review, additional evidence, or a controlled experiment.

### 7.2 Experiment design and formal specification — implemented

Located in:

- `rsi_engine/experiments/design/experiment_designer.py`
- `rsi_engine/experiments/specification/experiment_specification.py`

The experiment designer generates structured research proposals from inspection findings and baseline metadata.

The current proposal set includes:

- **RSI-EXP-001:** Validation-only prediction-threshold calibration.
- **RSI-EXP-002:** Frozen versus partially fine-tuned encoder comparison.

Formal specifications define objectives, independent and controlled variables, evaluation metrics, acceptance criteria, resource requirements, artifact policies, and safety constraints.

For threshold calibration, the primary selection metric is `macro_f1_evaluable`. Benchmark A is the primary decision benchmark; Benchmark B is supporting evidence and cannot override the Benchmark A decision.

A generated proposal or valid specification is a plan, not an executed experiment. Resource limits and explicit scientific approval are required before authorization.

### 7.3 Authorization and controlled experiment execution — implemented foundations

Located in `rsi_engine/experiments/execution/`:

**`experiment_executor.py`**

Implements `authorize_experiment()`. It revalidates the target specification and checks resource preflight and explicit scientific approval.

**`experiment_runner.py`**

Implements `run_experiment()`. It rechecks authorization and dispatches only to explicitly supplied, trusted handlers. The runner does not dynamically import executable code or evaluate code supplied through experiment specifications.

The runner is an execution framework; each experiment still requires its own trusted handler and appropriate integration tests.

### 7.4 Validation-only threshold calibration — implemented

Located in `rsi_engine/experiments/calibration/threshold_calibration.py`.

The calibration module implements the stages required to fit, assess, select, and refit prediction-threshold strategies.

| Function | Responsibility |
|---|---|
| `partition_validation_rows()` | Creates a deterministic, disjoint calibration/assessment partition. |
| `partition_benchmark_masks()` | Applies the same row partition to both benchmark masks while preserving their label-level annotation masks. |
| `fit_thresholds()` | Fits global and per-label threshold strategies using calibration observations. |
| `evaluate_thresholds()` | Evaluates frozen strategies on independent assessment observations without refitting. |
| `calibrate_and_assess_benchmarks()` | Runs the fit-and-assess process independently for Benchmarks A and B. |
| `select_threshold_strategy()` | Selects the strategy using the predeclared Benchmark A assessment objective. |
| `refit_selected_thresholds()` | Refits the selected strategy separately for each benchmark using permitted validation observations. |

The calibration protocol follows these rules:

1. Only the validation split is used for threshold calibration and strategy selection.
2. One deterministic row-level partition is created before applying benchmark masks.
3. Calibration and assessment observations are disjoint.
4. Benchmark A and Benchmark B retain their separate label-level masks and definitions.
5. Global and per-label strategies are fitted on calibration observations and assessed without refitting on assessment observations.
6. Benchmark A assessment `macro_f1_evaluable` determines the selected strategy.
7. Benchmark B provides supporting evidence and cannot override the Benchmark A decision.
8. A global strategy is preferred when the Benchmark A scores are tied within the configured tolerance.
9. After selection, separate final threshold configurations are refitted for Benchmarks A and B using permitted validation observations.
10. Final threshold configurations must be frozen before official test evaluation.

Per-label calibration applies minimum positive and negative support requirements. Labels with insufficient support use the selected global threshold.

The calibration path uses the application's mask-aware evaluation implementation so partial and unknown annotations are not silently treated as negatives.

### 7.5 Real validation inference and isolated worker — implemented

Located in:

- `rsi_engine/experiments/calibration/validation_inference.py`
- `rsi_engine/experiments/execution/threshold_inference_worker.py`

The validation inference adapter loads the existing baseline configuration, label vocabulary, and trained checkpoint, then generates predictions using the validation dataset only.

It reconstructs the two validation benchmark masks and checks prediction, target, mask, and label alignment.

The isolated worker executes this inference workflow in a separate process and serializes validated outputs to a temporary artifact. It does not access the official test split or modify model weights, label vocabulary, checkpoint files, or original datasets.

### 7.6 Resource-monitored threshold-calibration handler — implemented

Located in `rsi_engine/experiments/execution/threshold_calibration_handler.py`.

The handler coordinates the threshold experiment and supervises the isolated inference worker. Its responsibilities include:

- Validating the experiment type, specification, and execution context.
- Building the threshold grid from the committed experiment specification.
- Starting the worker as a subprocess.
- Monitoring worker process-tree resident memory and elapsed runtime.
- Stopping the worker if a configured resource limit is exceeded.
- Validating and loading worker output.
- Coordinating Benchmark A and Benchmark B calibration and assessment.
- Selecting the strategy using the predefined decision rule.
- Refitting the selected strategy when assessment support permits selection.
- Returning structured results, inference metadata, resource usage, final thresholds, and safety declarations.

The current threshold-calibration specification sets an upper memory limit of **6 GB** and an upper runtime limit of **60 minutes**. Memory monitoring is based on the worker process tree; it is not an operating-system-wide memory reservation.

Intermediate inference artifacts are temporary. Persistent experiment-result storage remains a separate orchestration responsibility.

The focused handler test suite currently contains six tests and the latest local run reported **6 passed**. This verifies the tested software contracts; it does not establish that the real validation experiment has been executed or that the model has improved.

### 7.7 Experiment result storage, validation, and comparison — implemented foundations

Located in `rsi_engine/experiments/results/`:

| Module | Responsibility |
|---|---|
| `experiment_result_store.py` | Saves, loads, and lists experiment execution records using unique run identifiers and atomic writes. |
| `experiment_validator.py` | Checks result structure, execution status, provenance, and environment evidence. |
| `experiment_comparator.py` | Compares candidate validation metrics with the matching baseline benchmark. |

The validator distinguishes structural validity, execution validity, provenance validity, environment validity, and scientific admissibility. A completed execution is not automatically scientifically admissible; the current validator does not independently certify scientific validity.

The comparator supports separate Benchmark A and Benchmark B comparisons. It uses the primary metric `macro_f1_evaluable` and does not promote checkpoints.

A positive metric difference is not, by itself, proof of scientific improvement.

### 7.8 Environment discovery and provenance — implemented foundations

Located in `rsi_engine/environment/`.

The environment subsystem provides environment discovery, runtime and package inspection, compatibility analysis, environment management workflows, and provenance capture. These components provide a foundation for recording and assessing execution environments.

Environment discovery and preparation are separate from research inspection and experiment authorization.

### 7.9 Current execution boundary

The repository now contains a concrete threshold-calibration handler, isolated inference worker, calibration and selection functions, and result-management foundations.

The following distinctions remain essential:

- An implemented handler does not mean it has been executed against the real baseline.
- A passing unit test does not establish a real experimental result.
- A completed execution does not automatically establish scientific admissibility.
- A metric improvement does not automatically authorize checkpoint promotion.
- The complete desktop-driven recursive research workflow is not yet operational.

The next milestone is to connect the approved threshold-calibration specification, trusted handler, runner, result store, validator, and comparator into one controlled real-data execution path.

## 8. Current experimental and scientific reference

The established baseline is the Ankh Base frozen-encoder CNN experiment in:

```text
outputs/ankh_base_cnn_frozen_baseline/
```

The baseline is a reference artifact, not a claim of strong predictive performance. Its encoder was frozen; it therefore measures a frozen-feature CNN setup rather than the benefit of task-specific encoder fine-tuning.

The two validation benchmarks have separate definitions and must be compared independently:

- **Benchmark A:** strict validation benchmark and primary benchmark for threshold-strategy selection.
- **Benchmark B:** broader supporting validation benchmark; it provides corroborating evidence and cannot override the predeclared primary decision rule.

For the threshold study, the primary selection metric is `macro_f1_evaluable`. Other metrics, including micro F1 and macro AUPRC, are supporting measures. Minimum support requirements and acceptance criteria must be fixed before execution.

The held-out test set remains reserved for final evaluation after the candidate and all selection decisions have been frozen. Test metrics must not be repeatedly consulted during development or used to select thresholds.

## 9. Phase 2 implementation status

| Area | Status | Meaning |
|---|---|---|
| System inventory and baseline inspection | Implemented | Read-only inspection components exist. |
| Evidence inspection and scientific audit | Implemented | Structured findings and scientific limitations are reported. |
| Research report orchestration | Implemented | Inspection components are coordinated by the research controller. |
| Experiment design | Implemented | Research findings generate structured experiment proposals. |
| Formal experiment specification | Implemented | Objectives, constraints, metrics, and resource requirements are specified and validated. |
| Explicit authorization | Implemented | Resource preflight and scientific approval are required. |
| Trusted experiment runner | Implemented | Dispatches only to explicitly supplied handlers. |
| Environment discovery and provenance | Implemented foundations | Environment inspection and provenance components exist. |
| Threshold calibration | Implemented | Global and per-label strategies are fitted and assessed. |
| Shared Benchmark A/B partition | Implemented | One deterministic row partition is applied to both benchmark masks. |
| Cross-benchmark strategy selection | Implemented | Benchmark A assessment `macro_f1_evaluable` is primary; Benchmark B is supporting evidence. |
| Final threshold refitting | Implemented | Selected strategy is refitted independently for both benchmarks using validation observations. |
| Validation inference adapter | Implemented | Loads the existing checkpoint and generates validation predictions. |
| Isolated inference worker | Implemented | Executes inference separately and writes validated temporary output. |
| Resource-monitored threshold handler | Implemented | Monitors worker runtime and process-tree memory and coordinates calibration. |
| Threshold handler unit tests | Implemented | Latest local focused run: 6 passed. |
| Experiment result persistence | Implemented foundation | Atomic result storage API exists; end-to-end orchestration still needs integration. |
| Experiment result validation | Implemented with limitations | Structural, execution, provenance, and environment checks exist; scientific admissibility is not independently certified. |
| Validation benchmark comparison | Implemented with limitations | A/B metric comparison exists; it does not promote checkpoints. |
| Real threshold-calibration experiment | Not yet executed | The actual validation dataset and baseline checkpoint have not yet been run through the complete handler workflow. |
| Complete execution-to-result integration | Pending | Connect authorization, handler dispatch, result persistence, validation, and comparison. |
| Independent scientific verification | Pending | Verify metric correctness, masks, support, reproducibility, and protocol compliance. |
| Candidate promotion and rollback | Pending | No validated automated champion-promotion path is established. |
| Fine-tuning experiment execution | Pending | The specification exists, but the actual training handler and controlled experiment remain outstanding. |
| Desktop application integration | Pending | The complete RSI workflow is not yet demonstrated through the PySide6 interface. |
| Recursive research feedback | Pending | Verified experiment outcomes must inform subsequent research and experiment design. |

## 10. Remaining work — recommended implementation sequence

The remaining work focuses on completing integration and obtaining the first real experimental result. Threshold calibration, strategy selection, and final refitting are implemented foundations and should not be described as unimplemented.

### 10.1 Integrate the threshold handler with controlled execution

Connect the threshold-calibration handler to the trusted handler registry supplied to `run_experiment()`. Preserve the authorization decision, approved specification, resource requirements, execution context, and handler output. The handler must remain inaccessible through untrusted specification-provided code.

### 10.2 Connect execution to persistent result storage

Connect the runner result to `experiment_result_store.py`. Persist the execution result, specification snapshot, and required provenance in a traceable record. Record failed and rejected executions where appropriate.

### 10.3 Execute the real validation-only threshold experiment

After the specification passes resource preflight and receives explicit scientific approval, execute RSI-EXP-001 against the actual baseline checkpoint and validation dataset.

Record:

- Baseline checkpoint identity.
- Dataset and validation split identity.
- Label vocabulary and ordering.
- Evaluation implementation.
- Benchmark A and Benchmark B definitions.
- Random seed and calibration/assessment row indices.
- Threshold grid and minimum support requirements.
- Calibration and assessment metrics.
- Selected strategy and selection rationale.
- Final benchmark-specific threshold configurations.
- Runtime and worker process-tree memory usage.

Do not use official test data or test metrics for calibration, strategy selection, or candidate ranking.

### 10.4 Validate and compare the stored experiment

Run the experiment-result validator and compare the completed result separately against the corresponding Benchmark A and Benchmark B baseline metrics. Resolve missing or inconsistent provenance before interpreting metric differences.

The current validator does not independently certify scientific admissibility. Independent scientific verification remains necessary.

### 10.5 Establish independent scientific verification

Verify reproducibility and ensure that results are not caused by annotation-mask errors, data leakage, insufficient support, metric implementation differences, or invalid benchmark comparisons.

Distinguish successful execution from scientifically verified improvement.

### 10.6 Implement candidate lifecycle controls

Once independent verification is established, design candidate registration, promotion, version tracking, and rollback. The existing baseline must remain immutable.

### 10.7 Implement and evaluate model-improvement experiments

Implement the fine-tuning handler for RSI-EXP-002. Preserve a frozen-encoder control, identical data splits and label definitions, isolated candidate artifacts, explicit resource limits, validation-only model selection, and independent verification.

### 10.8 Integrate the RSI workflow into the desktop application

Expose inspection reports, experiment proposals, specification review, explicit approval, execution status, result comparison, and research history through the PySide6 application.

The existing Phase 1 annotation and inference workflow must remain unaffected.

### 10.9 Close the recursive research loop

Use independently verified experiment outcomes to update research evidence, refine hypotheses, avoid repeating unsuccessful approaches, and prioritize subsequent experiments.

This is the stage at which RSI-Enzyme can begin demonstrating a genuinely recursive research process rather than simply automating experiment execution.

## 11. Safety, reproducibility, and scientific integrity

The following rules govern the implementation and future experiments:

1. Keep the established baseline checkpoint and its artifacts immutable.
2. Keep original dataset files and the original training pipeline unchanged during the current calibration work.
3. Do not use official test metrics for threshold fitting, strategy selection, candidate ranking, or promotion.
4. Preserve partial-annotation masks; unknown targets must not be interpreted as negatives.
5. Use the same deterministic row partition for both validation benchmark masks.
6. Keep Benchmark A and Benchmark B as separate evaluation definitions.
7. Require explicit scientific approval and resource preflight before execution.
8. Dispatch only to explicitly registered, trusted experiment handlers.
9. Preserve experiment specifications, runtime configuration, result records, and provenance.
10. Distinguish execution success, metric improvement, scientific admissibility, and model promotion. They are different decisions.
11. Record failed and rejected experiments; do not silently discard them.
12. Do not claim a model improvement until independent verification supports that conclusion.

## 12. Computational constraints

The primary local development target remains an Apple M2 Pro with 16 GB unified memory, macOS, Python, PyTorch, and MPS where supported. Experiment specifications must declare resource limits before execution. The architecture should not assume CUDA or an external GPU is available locally.

The system should preserve the existing notebook and training workflow. Resource-intensive model fine-tuning can be evaluated separately on suitable GPU infrastructure, but any such execution must use isolated candidate artifacts and the same validation/test integrity rules.

## 13. Long-term vision

RSI-Enzyme is intended to become more than an enzyme annotation interface or an automated training launcher. Its long-term objective is a research system that can inspect its own scientific workflow, formulate testable hypotheses, plan and execute controlled experiments, verify the resulting evidence, and use validated findings to guide subsequent research.

The defining property is not the ability to change code or improve a metric. It is the ability to establish, with reproducible evidence, whether a proposed change genuinely improves the system and whether that improvement is safe to retain.

---

## Project Status

**Phase 1 — Application Foundation:** Completed. The existing desktop application and baseline predictive workflow remain unchanged.

**Phase 2 — Recursive Self-Improvement Engine:** Active implementation. Inspection, research planning, formal experiment specification, authorization, trusted execution dispatch, environment inspection, validation-only threshold calibration, cross-benchmark strategy selection, final threshold refitting, isolated inference, and resource-monitored threshold execution foundations are present.

The threshold-calibration handler has passed its latest focused local unit-test run. The real validation experiment has not yet been executed. Execution-to-result integration, independent scientific verification, candidate lifecycle controls, fine-tuning execution, desktop integration, and recursive research feedback remain outstanding.

**Guiding principle:** Every improvement must be evidence-based, experimentally validated, reproducible, and traceable.
