from __future__ import annotations

import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "research" / "external_validation"


def test_experiment_configs_are_valid() -> None:
    configs = sorted((BASE / "CONFIGS").glob("*.json"))
    assert {path.stem for path in configs} == {"A", "B", "C", "D", "E", "F"}
    for path in configs:
        config = json.loads(path.read_text(encoding="utf-8"))
        assert config["warmup_seed"] in config["seeds"]
        assert len(config["seeds"]) >= 6


def test_recorded_run_artifacts_exist() -> None:
    runs = sorted((BASE / "RUNS").glob("*.json"))
    assert runs
    latest = json.loads(runs[-1].read_text(encoding="utf-8"))
    assert latest["summary"]["completed"] == 6
    assert latest["summary"]["failed"] == 0
    run_id = latest["run_id"]
    for name in "ABCDEF":
        result_path = BASE / "RESULTS" / f"{name}_{run_id}.json"
        raw_path = BASE / "RAW" / f"{name}_{run_id}.jsonl"
        assert result_path.is_file()
        assert raw_path.is_file()
        assert raw_path.stat().st_size > 0


def test_report_and_charts_generated() -> None:
    report = BASE / "REPORTS" / "COGNITIVE_MMU_EXTERNAL_VALIDATION.md"
    assert report.is_file()
    text = report.read_text(encoding="utf-8")
    for section in ("Abstract", "Results", "Limitations", "Conclusion", "Reproduction instructions"):
        assert section in text
    assert list((BASE / "plots").glob("*.svg"))
