# RSI-Enzyme Annotation
## Recursive Self-Improvement for Enzyme Annotation

**Project:** RSI-Enzyme Annotation  
**Current status:** Phase 1 — Application Foundation Completed  
**Next milestone:** Phase 2 — Recursive Self-Improvement Engine  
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
4. Enable autonomous identification of potential weaknesses in data, representations, model architectures, training procedures, and evaluation.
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

**Status: In active implementation. The inspection, planning, authorization, execution-dispatch, result-management, comparison, and validation-only threshold-calibration foundations are present in the repository. The complete experiment-to-promotion loop is not yet operational.**

Phase 2 turns the Phase 1 annotation application and frozen Ankh baseline into a controlled research environment. The intended RSI loop is to inspect the system, identify evidence-backed weaknesses, formulate hypotheses, specify and authorize experiments, execute trusted experiment handlers, assess results, independently verify claims, and use verified findings to guide subsequent research.

The current implementation is deliberately more conservative than an autonomous self-modifying agent. Several modules are read-only or planning-only; execution requires a valid specification, resource preflight, explicit scientific approval, and a registered trusted handler. The existence of an execution framework does not mean that model-training or threshold-calibration experiments have already been run.

## 7. Phase 2 architecture and current implementation

The following diagram maps the implemented modules, their relationships, the current threshold-calibration path, and the outstanding work.

![RSI-Enzyme Phase 2 architecture and implementation status](RSI_Enzyme_Annotator/rsi_engine_phase2_architecture.svg)

[Open the Phase 2 architecture diagram](RSI_Enzyme_Annotator/rsi_engine_phase2_architecture.svg)

### 7.1 Inspection and research reporting — implemented

Located in `RSI_Enzyme_Annotator/rsi_engine/inspection/`:

| Component | Responsibility |
|---|---|
| `system_inventory.py` | Inventories project files, directories, metadata, and output candidates. |
| `baseline_inspector.py` | Inspects the selected baseline's configuration, model metadata, label vocabulary, training history, and artifacts. |
| `evidence_inspector.py` | Examines saved metrics, training history, configuration consistency, artifacts, and validation-report evidence. |
| `scientific_auditor.py` | Produces structured scientific findings and distinguishes severity and evidence limitations. |

`orchestration/research_controller.py` coordinates these inspectors through `build_research_report()`. Its research-report path is read-only: it does not train, load checkpoint weights, or modify project files. The same controller also exposes `build_research_design()`, which connects inspection to experiment design and specification validation.

An audit finding is not automatically proof that the model is invalid. Findings can require review, additional evidence, or a controlled experiment.

### 7.2 Experiment design and formal specification — implemented

Located in `experiments/design/experiment_designer.py` and `experiments/specification/experiment_specification.py`:

- The designer converts research findings and baseline metadata into structured experiment proposals.
- The current proposal set includes validation-only threshold calibration (`RSI-EXP-001`) and frozen-versus-partial encoder fine-tuning (`RSI-EXP-002`), where the baseline metadata supports that proposal.
- Specifications define research objectives, independent and controlled variables, metrics, acceptance criteria, resource requirements, artifact policies, and safety constraints.
- Validation checks the specification structure, resource preflight, and scientific-review/approval state.

A generated proposal or valid specification is a plan, not an executed experiment. Resource limits and scientific approval must be supplied before authorization can succeed.

### 7.3 Authorization and controlled dispatch — framework implemented

Located in `experiments/execution/`:

- `experiment_executor.py` implements `authorize_experiment()`, which revalidates the specification report and requires resource preflight and explicit, recorded scientific approval.
- `experiment_runner.py` implements `run_experiment()`, which rechecks authorization and dispatches only to an explicitly supplied trusted handler for the declared experiment type.
- The runner does not use dynamic imports or `eval` to discover executable code.

**Important boundary:** this is an authorization and dispatch framework. A registered handler still needs to be implemented and tested for each real experiment. In particular, the presence of a runner does not establish that checkpoint inference, model fine-tuning, or the threshold study has been executed end-to-end.

### 7.4 Result storage, validation, and comparison — foundations implemented

Located in `experiments/results/`:

| Module | Current responsibility |
|---|---|
| `experiment_result_store.py` | Stores runner results as strict JSON records using atomic, no-overwrite writes; supports loading and listing records. |
| `experiment_validator.py` | Checks result structure, execution status, timestamps, and required provenance. It deliberately does not currently certify scientific admissibility. |
| `experiment_comparator.py` | Compares validation metrics and loads baseline metrics separately for Benchmark A or Benchmark B. Stored-result comparison checks completed execution and matching baseline, dataset, split, and benchmark provenance. |

The comparator reads baseline metrics from `validation_benchmarks`; it does not use the official test metrics for candidate selection. A positive metric difference is not, by itself, a scientific verification or promotion decision. The current comparison result explicitly leaves scientific admissibility false and checkpoint promotion false.

### 7.5 Validation-only threshold calibration — implemented foundation; experimental integration still in progress

Located in `experiments/calibration/threshold_calibration.py`.

The current module contains the following functions:

| Function | Role |
|---|---|
| `partition_validation_rows()` | Creates a deterministic, disjoint row-level calibration/assessment partition. The current default is 80% calibration and 20% assessment, using a recorded random seed and floor-based row count. |
| `partition_benchmark_masks()` | Applies the same row indices to the two benchmark masks while retaining their two-dimensional, label-level structure. It checks that Benchmark A is a row-level subset of Benchmark B. |
| `fit_thresholds()` | Fits global and per-label threshold configurations on calibration observations. It does not choose between the strategies. |
| `evaluate_thresholds()` | Scores the already-fitted global and per-label thresholds on assessment observations without refitting them. |
| `calibrate_and_assess_benchmarks()` | Applies the shared row partition and performs separate fit/assessment operations for Benchmark A and Benchmark B. |
| `calibrate_thresholds()` | Retains the earlier calibration API for compatibility with the existing tests; it is not the intended independent assessment workflow for the new experiment. |

The threshold study follows several important methodological constraints:

1. **The official test split is held out.** It must not be used to fit thresholds, choose a strategy, rank experiments, or promote a candidate.
2. **The row partition is shared.** One deterministic row-level split is created before either benchmark mask is sliced. This prevents the same validation row from appearing in calibration for one benchmark and assessment for the other.
3. **The benchmark definitions remain distinct.** Benchmark A is the stricter subset of Benchmark B. Their separate label-level masks must be retained; they are not calibration and assessment stages.
4. **Threshold fitting and strategy assessment are separate.** Candidate thresholds are fitted on calibration rows and both frozen strategies are assessed on separate rows.
5. **The application evaluator is the metric authority.** The calibration path is designed to use the existing mask-aware evaluation implementation so unknown/partial annotations are not silently treated as negatives.

The latest committed calibration test module contains 37 tests. These tests exercise the synthetic/unit-test path and software contracts; they are not evidence that the real CLEAN100 benchmark experiment has run or that threshold calibration improves the classifier.

**Not yet present in the committed calibration module:** a separate cross-benchmark strategy selector, a final refit/freeze stage using all permitted validation rows after strategy selection, and an end-to-end experiment handler that obtains predictions/masks from the real application pipeline, persists the complete study, and submits the result to the validator/comparator. These are explicit next implementation steps, not completed capabilities.

## 8. Current experimental and scientific reference

The established baseline is the Ankh Base frozen-encoder CNN experiment in:

```text
RSI_Enzyme_Annotator/outputs/ankh_base_cnn_frozen_baseline/
```

The baseline is a reference artifact, not a claim of strong predictive performance. The encoder was frozen in this baseline; therefore, it measures a frozen-feature CNN setup rather than the benefit of task-specific encoder fine-tuning.

The two established validation benchmarks have separate definitions and must be compared independently:

- **Benchmark A:** strict validation benchmark; primary benchmark for the planned threshold-strategy decision.
- **Benchmark B:** broader supporting validation benchmark; it provides corroborating evidence and must not override the predeclared primary decision rule.

For the planned threshold study, the primary selection metric is `macro_f1_evaluable`, consistent with the mask-aware application evaluator. Other metrics (including micro F1 and macro AUPRC) should be reported as supporting measures. The exact acceptance criteria and minimum support rules must be fixed before the real experiment is run.

The held-out test set remains reserved for a final evaluation after the candidate and all selection decisions have been frozen. Repeatedly consulting test metrics during development would compromise its role as an independent estimate.

## 9. Phase 2 implementation status

| Area | Status | What this status means |
|---|---|---|
| System inventory and baseline inspection | Implemented | Read-only inspection modules exist. |
| Evidence inspection and scientific audit | Implemented | Structured findings and audit reports exist; findings can still require review. |
| Research report orchestration | Implemented | Controller coordinates inspection components. |
| Experiment design | Implemented | Deterministic proposals are generated from research findings. |
| Formal experiment specification | Implemented | Specification and validation framework exists; resource/review gates still need valid inputs. |
| Explicit authorization | Implemented | Authorization checks exist; this is not autonomous approval. |
| Trusted handler dispatch | Framework implemented | Runner exists; real experiment handlers and runtime integration remain to be completed. |
| Result persistence | Implemented | Atomic result storage API exists. |
| Result validation | Implemented with limitations | Structural, execution, and provenance checks exist; scientific admissibility is not certified. |
| Validation baseline comparison | Implemented with limitations | A/B baseline comparison APIs exist; comparison is not promotion or independent verification. |
| Threshold fit/assessment and shared A/B partition | Implemented foundation | Functions and synthetic tests exist; real benchmark experiment has not been run. |
| Cross-benchmark strategy selection | Pending | Must use the predeclared primary Benchmark A assessment metric; B is supporting evidence. |
| Final threshold refit and freeze | Pending | Refit the selected strategy separately for A and B on all permitted validation rows, then freeze before test evaluation. |
| Real-data experiment handler | Pending | Connect model inference, actual validation predictions, A/B masks, calibration, assessment, provenance, and result storage. |
| Independent scientific verification | Pending | Verify evaluator correctness, support, reproducibility, protocol compliance, and result provenance. |
| Candidate model promotion and rollback | Pending | No automated or validated champion-promotion path is established. |
| Desktop application integration | Pending | The RSI engine is not yet demonstrated as an end-to-end workflow in the PySide6 interface. |
| Recursive research feedback | Pending | Use verified outcomes to update research priorities and design subsequent experiments. |

## 10. Remaining work — recommended implementation sequence

The remaining work is deliberately ordered to avoid claiming scientific results before the relevant controls exist.

### 10.1 Complete and test threshold strategy selection

Implement a separate selector that consumes only the independent assessment results from the two benchmarks. Benchmark A's assessment `macro_f1_evaluable` is the primary decision criterion. Benchmark B is supporting evidence and must not override A. Insufficient assessment support must prevent a winner from being declared; ties need a predeclared deterministic rule.

### 10.2 Refit and freeze final thresholds

After selecting the strategy, fit the selected strategy separately for Benchmark A and Benchmark B using all permitted validation observations and their respective masks. Record the exact thresholds, label order, support counts, benchmark definition, split, seed, and selection rationale. Freeze these artifacts before any official test evaluation.

### 10.3 Implement a real threshold-calibration experiment handler

Provide a trusted handler for `RSI-EXP-001` that explicitly receives its runtime dependencies. It must use the existing trained checkpoint and the authoritative application prediction/evaluation functions; preserve partial-annotation masks; avoid modifying model weights, labels, source datasets, the baseline checkpoint, and the original training pipeline; and record reproducible provenance. The synthetic unit fixtures must not be mistaken for experimental evidence.

### 10.4 Integrate execution, storage, validation, and comparison

Connect the approved specification, handler result, runner, result store, validator, and A/B comparator into one traceable execution path. Define and validate a complete provenance contract. A result should remain scientifically unverified until the independent checks have passed.

### 10.5 Execute the real validation experiment

Run the approved experiment on the actual validation predictions and benchmark masks. Record the environment, checkpoint identity, dataset identity, evaluation implementation, random seed, partition indices, thresholds, support, metrics, and resource use. Report both A and B. Do not use the official test split to choose thresholds or a strategy.

### 10.6 Build independent verification and candidate lifecycle controls

Verify that the result is reproducible and that the claimed improvement is not caused by mask errors, leakage, unsupported labels, metric implementation differences, or an invalid comparison. Only then design a controlled candidate registration, promotion, and rollback mechanism. The baseline must remain immutable.

### 10.7 Implement and evaluate model-improvement experiments

Once the threshold experiment path is reliable, implement the fine-tuning experiment with explicit resource budgets, an unchanged frozen-baseline control, isolated candidate artifacts, validation-only selection, and independent verification. Broader representation and architecture experiments should follow the same controls.

### 10.8 Integrate the RSI workflow into the desktop application

Expose inspection reports, experiment proposals, specification review, explicit approval, execution status, result comparison, and research history in the PySide6 application. The working annotation and inference workflow must remain unaffected.

### 10.9 Close the recursive research loop

Use verified experiment outcomes—not unverified metric changes—to update evidence, revise hypotheses, avoid repeating failed approaches, and prioritise subsequent experiments. This is the point at which the system can begin to demonstrate a genuinely recursive research process.

## 11. Safety, reproducibility, and scientific integrity

The following rules govern the implementation and future experiments:

1. Keep the established baseline checkpoint and its artifacts immutable.
2. Keep the original dataset files and original training pipeline unchanged during the current calibration work.
3. Do not use official test metrics for threshold fitting, strategy selection, candidate ranking, or promotion.
4. Preserve partial-annotation masks; unknown targets must not be interpreted as negatives.
5. Use the same deterministic row partition for both validation benchmark masks.
6. Keep Benchmark A and Benchmark B as separate evaluation definitions.
7. Require explicit scientific approval and resource preflight before execution.
8. Dispatch only to explicitly registered, trusted experiment handlers.
9. Preserve complete experiment specifications, runtime configuration, result records, and provenance.
10. Distinguish execution success, metric improvement, scientific admissibility, and model promotion. They are different decisions.
11. Record failed and rejected experiments; do not silently discard them.
12. Do not claim a model improvement until independent verification supports that conclusion.

## 12. Computational constraints

The primary local development target remains an Apple M2 Pro with 16 GB unified memory, macOS, Python, PyTorch, and MPS where supported. Experiment specifications must declare resource limits before execution. The architecture should not assume that CUDA or an external GPU is available locally.

The system should preserve the existing notebook and training workflow. Resource-intensive model fine-tuning can be evaluated separately on suitable GPU infrastructure, but any such execution must use isolated candidate artifacts and the same validation/test integrity rules.

## 13. Long-term vision

RSI-Enzyme is intended to become more than an enzyme annotation interface or an automated training launcher. Its long-term objective is a research system that can inspect its own scientific workflow, formulate testable hypotheses, plan and execute controlled experiments, verify the resulting evidence, and use validated findings to guide subsequent research.

The defining property is not the ability to change code or improve a metric. It is the ability to establish, with reproducible evidence, whether a proposed change genuinely improves the system and whether that improvement is safe to retain.

---

## Project Status

**Phase 1 — Application Foundation:** Completed.

**Phase 2 — Recursive Self-Improvement Engine:** In active implementation. Core inspection, planning, authorization, execution-dispatch, result-management, comparison, and threshold-calibration foundations are present. Real experiment execution, strategy selection, final refitting, independent verification, application integration, promotion controls, and recursive feedback remain outstanding.

**Guiding principle:** Every improvement must be evidence-based, experimentally validated, reproducible, and traceable.
