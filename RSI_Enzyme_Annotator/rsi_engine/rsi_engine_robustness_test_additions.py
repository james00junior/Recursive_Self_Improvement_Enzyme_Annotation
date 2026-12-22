# Append these tests to the existing rsi_engine/tests/test_rsi_engine.py.
# They reuse its existing `project` fixture, BASELINE constant, and imports.

def test_evidence_inspector_flags_missing_history_columns(project: Path) -> None:
    history_path = project / "outputs" / BASELINE / "results" / "training_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "train_loss"])
        writer.writeheader()
        writer.writerow({"epoch": 1, "train_loss": 0.7})

    report = build_evidence_inspection(project, BASELINE)

    findings_text = str(report["findings"]).lower()
    assert "benchmark_a_macro_f1" in findings_text
    assert "benchmark_b_macro_f1" in findings_text
    assert report["evidence_status"] == "requires_review"


def test_evidence_inspector_flags_empty_history(project: Path) -> None:
    history_path = project / "outputs" / BASELINE / "results" / "training_history.csv"
    history_path.write_text(
        "epoch,train_loss,benchmark_a_macro_f1,benchmark_b_macro_f1\n",
        encoding="utf-8",
    )

    report = build_evidence_inspection(project, BASELINE)

    assert report["evidence_status"] == "requires_review"
    assert "empty" in str(report["findings"]).lower()


def test_evidence_inspector_flags_non_numeric_history_values(project: Path) -> None:
    history_path = project / "outputs" / BASELINE / "results" / "training_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "epoch",
                "train_loss",
                "benchmark_a_macro_f1",
                "benchmark_b_macro_f1",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "epoch": "one",
            "train_loss": "not-a-number",
            "benchmark_a_macro_f1": "0.2",
            "benchmark_b_macro_f1": "0.1",
        })

    report = build_evidence_inspection(project, BASELINE)

    assert report["evidence_status"] == "requires_review"
    assert report["findings"]


def test_evidence_inspector_reports_missing_experiment_record(project: Path) -> None:
    experiment_path = (
        project / "outputs" / BASELINE / "results" / "experiment_record.json"
    )
    experiment_path.unlink()

    report = build_evidence_inspection(project, BASELINE)

    assert report["evidence_status"] == "requires_review"
    assert report["findings"]


def test_evidence_inspector_reports_malformed_config_json(project: Path) -> None:
    config_path = project / "outputs" / BASELINE / "config.json"
    config_path.write_text('{"model_name": "fixture-encoder",', encoding="utf-8")

    # A malformed evidence file should be reported, not silently accepted.
    # If the current inspector raises, pytest will expose that robustness gap.
    report = build_evidence_inspection(project, BASELINE)

    assert report["evidence_status"] == "requires_review"
    assert report["findings"]
