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

**Status: Planned**

## 7. Phase 2 Overview

Phase 2 will introduce the central research capability of RSI-Enzyme: a system capable of investigating and improving its own scientific and computational workflows.

The RSI engine will operate through the existing desktop application.

Rather than functioning as a conventional prediction interface, the application will become a research control environment in which the system can inspect its current capabilities, identify weaknesses, formulate hypotheses, execute experiments, evaluate results, and retain validated improvements.

The existing annotation and prediction infrastructure will serve as the foundation for these activities.

## 8. RSI Architecture

The planned architecture consists of several interconnected components.

### 8.1 Research and Reasoning Engine

Responsible for analysing the current state of the system and determining where improvements may be possible.

Its responsibilities include:

- Inspecting model configurations and experiment records.
- Analysing available evaluation results.
- Identifying weaknesses and research opportunities.
- Formulating testable hypotheses.
- Ranking potential experiments.
- Explaining the reasoning behind proposed improvements.

### 8.2 Scientific Audit Engine

Responsible for examining the scientific validity of the existing workflow.

Areas of investigation include:

- Dataset integrity and label quality.
- Protein sequence preprocessing.
- Training, validation, and test separation.
- Potential data leakage.
- Sequence similarity across dataset partitions.
- Multi-label classification methodology.
- EC classification hierarchy.
- Evaluation metrics and threshold selection.
- Model architecture and representation limitations.

The audit must distinguish confirmed issues from suspected weaknesses requiring further investigation.

A model that executes successfully is not necessarily scientifically valid.

### 8.3 Hypothesis and Experiment Planning Engine

Responsible for translating identified weaknesses into testable research hypotheses.

Each experiment should specify:

- Research question.
- Identified weakness or opportunity.
- Hypothesis.
- Proposed intervention.
- Experimental configuration.
- Evaluation metrics.
- Acceptance criteria.
- Computational requirements.
- Expected limitations.

Experiments should be selected according to scientific value, feasibility, and available computational resources.

### 8.4 Experiment Execution Engine

Responsible for implementing and executing candidate improvements.

Potential research directions include:

**Protein representations**
- Ankh Base versus Ankh Large.
- Frozen versus fine-tuned representations.
- Alternative embedding strategies.

**Model architectures**
- CNN-based architectures.
- Alternative sequence modelling architectures.
- Hybrid representation and classification approaches.

**Multi-label classification**
- Loss-function selection.
- Class imbalance handling.
- Threshold optimisation.
- Hierarchical EC prediction strategies.

**Data and training methodology**
- Label quality and completeness.
- Data splitting and leakage prevention.
- Regularisation.
- Optimisation strategies.
- Training efficiency.

These are research directions, not predetermined improvements. Each must be justified through evidence and controlled experimentation.

### 8.5 Evaluation and Verification Engine

Responsible for determining whether an experiment produces a genuine improvement.

Candidate models must be evaluated against the established baseline using consistent evaluation procedures.

The verification process should include:

- Reproducibility checks.
- Appropriate metric comparisons.
- Resource and runtime measurements.
- Validation of experimental configurations.
- Protection of the independent test set.
- Confirmation that improvements are not caused by data leakage or evaluation errors.

A candidate must not be accepted merely because one metric improves.

### 8.6 Model and Experiment Lifecycle Management

Responsible for preserving the history and integrity of the system.

The lifecycle will include:

- Baseline model registration.
- Candidate model registration.
- Experiment configuration tracking.
- Checkpoint and result preservation.
- Experiment provenance.
- Model comparison.
- Candidate promotion or rejection.
- Rollback to previously validated models.

The existing champion model must never be overwritten by an unverified candidate.

### 8.7 Recursive Research Policy

This component will allow the RSI system to use previous experimental outcomes to guide future research.

It should progressively improve its ability to:

- Identify promising research directions.
- Prioritise experiments.
- Recognise unsuccessful approaches.
- Avoid repeating unproductive experiments.
- Refine experiment-selection strategies.
- Build upon validated scientific findings.

This is the component that makes the system recursive rather than simply an automated model-training pipeline.

---

## 9. Planned RSI Improvement Cycle

The central RSI workflow will follow this sequence:

1. **Observe:** Inspect the current system, models, datasets, and experimental evidence.
2. **Diagnose:** Identify scientific, methodological, or computational weaknesses.
3. **Hypothesise:** Formulate evidence-based explanations for identified weaknesses.
4. **Plan:** Design an experiment with explicit objectives and acceptance criteria.
5. **Execute:** Implement and run the candidate experiment in an isolated environment.
6. **Evaluate:** Compare the candidate against the current validated baseline.
7. **Verify:** Independently check the validity and reproducibility of the results.
8. **Decide:** Accept, reject, or investigate the candidate further.
9. **Learn:** Record the outcome and use the findings to guide subsequent experiments.
10. **Repeat:** Initiate another improvement cycle.

The process should be iterative, measurable, and auditable.

## 10. Application Integration

The RSI capabilities will be integrated into the existing desktop application rather than developed as a disconnected command-line workflow.

The planned application modules include:

| Module | Planned responsibility |
|---|---|
| RSI Research | Research objectives, reasoning, and improvement cycles |
| Scientific Audit | Workflow inspection and weakness detection |
| Hypotheses | Research hypotheses and experiment proposals |
| Experiments | Experiment configuration, execution, and monitoring |
| Evaluation | Candidate versus baseline comparisons |
| Model Evolution | Model versions, promotion, and rollback |
| Research History | Experiment provenance and accumulated findings |

These modules will extend the existing application without compromising its working annotation functionality.

## 11. Computational Constraints

The RSI engine must operate within the available local hardware environment.

The primary development hardware is:

- Apple M2 Pro.
- 16 GB unified memory.
- macOS.
- Python-based machine learning environment.
- PyTorch with Apple MPS support where compatible.

The system should account for:

- Available memory.
- Model size.
- Embedding storage requirements.
- Training and inference batch sizes.
- Experiment runtime.
- Hardware compatibility.

Experiments should be prioritised according to their scientific value and computational feasibility.

The system should not assume access to NVIDIA GPUs, CUDA, external compute infrastructure, or unlimited resources.

## 12. Scientific Integrity and Safety

Recursive self-improvement must remain evidence-driven.

The following principles will govern Phase 2:

1. The established baseline must remain available for comparison.
2. Candidate experiments must operate independently of the validated champion.
3. The independent test set must be protected against repeated optimisation and information leakage.
4. Every experiment must preserve its configuration and provenance.
5. Improvements must be independently verified.
6. Unsuccessful experiments must be recorded rather than silently discarded.
7. Scientific correctness takes priority over metric optimisation.
8. Model promotion must be controlled and reversible.
9. The system must explain the evidence supporting its decisions.
10. Resource-intensive experiments must respect the available hardware constraints.

---

# 13. Phase 2 Initial Milestones

The implementation will proceed incrementally.

| Milestone | Deliverable |
|---|---|
| 2.1 | Baseline introspection and system inventory |
| 2.2 | Scientific audit engine |
| 2.3 | Evidence-backed weakness detection |
| 2.4 | Hypothesis generation and experiment planning |
| 2.5 | Isolated experiment execution |
| 2.6 | Automated evaluation and independent verification |
| 2.7 | Candidate model management and promotion |
| 2.8 | Recursive research feedback and experiment selection |
| 2.9 | Integration and testing of the complete RSI workflow |

The first milestone will establish a reliable understanding of the existing predictive system before any autonomous modification is permitted.

---

# 14. Long-Term Vision

RSI-Enzyme is intended to evolve beyond a conventional enzyme annotation application.

Its long-term objective is to demonstrate a practical research system capable of investigating its own limitations, developing scientific hypotheses, testing proposed improvements, and progressively enhancing its predictive capabilities.

The enzyme annotation domain provides a measurable environment in which these capabilities can be developed and evaluated.

The ultimate objective is not simply to build a better enzyme classifier.

It is to build a system that can **systematically investigate how to become better, experimentally establish whether it has improved, and use validated knowledge to guide its own subsequent development.**

---

## Project Status

**Phase 1 — Application Foundation:** Completed.

**Phase 2 — Recursive Self-Improvement Engine:** Planned; implementation begins with baseline introspection and scientific auditing.

**Guiding principle:** Every improvement must be evidence-based, experimentally validated, reproducible, and traceable.
