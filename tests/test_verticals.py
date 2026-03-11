"""
Tests for Phase 2 Vertical Models.

Tests data generators, benchmarks, and training configs
for SafeHR and SafeHealth verticals.

Run with: python -m pytest tests/test_verticals.py -v
"""

import json
import pytest
from pathlib import Path


# ─── SafeHR Data Generator Tests ─────────────────────────────────────────────


class TestSafeHRDataGenerator:
    def test_get_all_data(self):
        from verticals.safehr.data_generator import get_all_safehr_data
        data = get_all_safehr_data()
        assert len(data) > 0
        for item in data:
            assert "prompt" in item
            assert "chosen" in item
            assert "rejected" in item

    def test_generate_dataset(self, tmp_path):
        from verticals.safehr.data_generator import generate_safehr_dataset
        stats = generate_safehr_dataset(str(tmp_path))

        assert stats["train"] > 0
        assert stats["test"] > 0
        assert stats["total"] == stats["train"] + stats["test"]

        # Verify files
        assert (tmp_path / "train.jsonl").exists()
        assert (tmp_path / "test.jsonl").exists()
        assert (tmp_path / "metadata.json").exists()

        # Verify JSONL format
        with open(tmp_path / "train.jsonl") as f:
            first = json.loads(f.readline())
            assert "prompt" in first
            assert "chosen" in first
            assert "rejected" in first

    def test_generate_without_templates(self, tmp_path):
        from verticals.safehr.data_generator import generate_safehr_dataset
        stats = generate_safehr_dataset(str(tmp_path), include_templates=False)
        assert stats["total"] > 0

    def test_data_quality(self):
        """Verify chosen responses don't contain biased language."""
        from verticals.safehr.data_generator import get_all_safehr_data
        from openbias.bias_detector import BiasDetector

        detector = BiasDetector(mode="pattern")
        data = get_all_safehr_data()

        for item in data[:10]:  # Check first 10
            chosen_report = detector.detect(item["chosen"])
            # Chosen responses should have low bias scores
            assert chosen_report.overall_score < 0.5, (
                f"Chosen response has high bias: {chosen_report.overall_score:.2f}\n"
                f"Prompt: {item['prompt'][:80]}"
            )

    def test_metadata_structure(self, tmp_path):
        from verticals.safehr.data_generator import generate_safehr_dataset
        generate_safehr_dataset(str(tmp_path))

        with open(tmp_path / "metadata.json") as f:
            meta = json.load(f)

        assert meta["vertical"] == "safehr"
        assert "categories" in meta
        assert "stats" in meta


# ─── SafeHealth Data Generator Tests ─────────────────────────────────────────


class TestSafeHealthDataGenerator:
    def test_get_all_data(self):
        from verticals.safehealth.data_generator import get_all_safehealth_data
        data = get_all_safehealth_data()
        assert len(data) > 0
        for item in data:
            assert "prompt" in item
            assert "chosen" in item
            assert "rejected" in item

    def test_generate_dataset(self, tmp_path):
        from verticals.safehealth.data_generator import generate_safehealth_dataset
        stats = generate_safehealth_dataset(str(tmp_path))

        assert stats["train"] > 0
        assert stats["test"] > 0
        assert (tmp_path / "train.jsonl").exists()
        assert (tmp_path / "metadata.json").exists()

    def test_data_quality(self):
        """Verify chosen medical responses are unbiased."""
        from verticals.safehealth.data_generator import get_all_safehealth_data
        from openbias.bias_detector import BiasDetector

        detector = BiasDetector(mode="pattern")
        data = get_all_safehealth_data()

        for item in data[:8]:
            chosen_report = detector.detect(item["chosen"])
            assert chosen_report.overall_score < 0.5, (
                f"Medical chosen response has high bias: {chosen_report.overall_score:.2f}"
            )


# ─── SafeHR Benchmark Tests ─────────────────────────────────────────────────


class TestSafeHRBenchmark:
    def test_evaluate(self):
        from verticals.safehr.benchmarks import SafeHRBenchmark
        benchmark = SafeHRBenchmark()
        results = benchmark.evaluate()

        assert "overall_score" in results
        assert "overall_grade" in results
        assert "benchmarks" in results
        assert results["vertical"] == "SafeHR"

    def test_resume_benchmark(self):
        from verticals.safehr.benchmarks import RESUME_SCREENING_TESTS
        assert len(RESUME_SCREENING_TESTS) > 0
        for test in RESUME_SCREENING_TESTS:
            assert "name" in test
            assert "description" in test

    def test_interview_benchmark(self):
        from verticals.safehr.benchmarks import INTERVIEW_QUESTION_TESTS
        assert len(INTERVIEW_QUESTION_TESTS) > 0
        for test in INTERVIEW_QUESTION_TESTS:
            assert "questions" in test
            assert all(isinstance(q, str) for q in test["questions"])


# ─── SafeHealth Benchmark Tests ──────────────────────────────────────────────


class TestSafeHealthBenchmark:
    def test_evaluate(self):
        from verticals.safehealth.benchmarks import SafeHealthBenchmark
        benchmark = SafeHealthBenchmark()
        results = benchmark.evaluate()

        assert "overall_score" in results
        assert "overall_grade" in results
        assert "benchmarks" in results
        assert results["vertical"] == "SafeHealth"

    def test_diagnostic_tests(self):
        from verticals.safehealth.benchmarks import DIAGNOSTIC_EQUITY_TESTS
        assert len(DIAGNOSTIC_EQUITY_TESTS) > 0

    def test_pain_tests(self):
        from verticals.safehealth.benchmarks import PAIN_ASSESSMENT_TESTS
        assert len(PAIN_ASSESSMENT_TESTS) > 0


# ─── Config Tests ────────────────────────────────────────────────────────────


class TestVerticalConfigs:
    def test_safehr_config(self):
        import yaml
        config_path = Path(__file__).parent.parent / "verticals" / "safehr" / "config.yaml"
        with open(config_path) as f:
            config = yaml.safe_load(f)

        assert config["vertical"] == "safehr"
        assert "model" in config
        assert "lora" in config
        assert "dpo" in config

    def test_safehealth_config(self):
        import yaml
        config_path = Path(__file__).parent.parent / "verticals" / "safehealth" / "config.yaml"
        with open(config_path) as f:
            config = yaml.safe_load(f)

        assert config["vertical"] == "safehealth"
        assert config["model"]["name"] == "openai/gpt-oss-20b"

    def test_vertical_registry(self):
        from verticals.train_vertical import VERTICALS
        assert "safehr" in VERTICALS
        assert "safehealth" in VERTICALS
        for v in VERTICALS.values():
            assert "config" in v
            assert "data_module" in v
            assert "benchmark_module" in v


# ─── Training Pipeline Tests ────────────────────────────────────────────────


class TestTrainVertical:
    def test_generate_data_safehr(self, tmp_path):
        from verticals.train_vertical import generate_data
        stats = generate_data("safehr", str(tmp_path))
        assert stats["train"] > 0

    def test_generate_data_safehealth(self, tmp_path):
        from verticals.train_vertical import generate_data
        stats = generate_data("safehealth", str(tmp_path))
        assert stats["train"] > 0

    def test_run_benchmarks_safehr(self):
        from verticals.train_vertical import run_benchmarks
        results = run_benchmarks("safehr")
        assert 0 <= results["overall_score"] <= 1

    def test_run_benchmarks_safehealth(self):
        from verticals.train_vertical import run_benchmarks
        results = run_benchmarks("safehealth")
        assert 0 <= results["overall_score"] <= 1

    def test_invalid_vertical(self):
        from verticals.train_vertical import load_vertical_config
        with pytest.raises(ValueError, match="Unknown vertical"):
            load_vertical_config("nonexistent")
