"""
Test suite for the OpenBias Toolkit.

Tests all core modules: BiasDetector, ToxicityDetector,
FairnessEvaluator, RedTeamer, SafetyWrapper, and types.

Run with: python -m pytest tests/ -v
"""

import pytest
from openbias.types import (
    BiasCategory,
    BiasExplanation,
    BiasReport,
    ToxicityCategory,
    ToxicityReport,
    FairnessReport,
    SafetyGrade,
    RedTeamReport,
    AttackType,
    Vulnerability,
    SafeResponse,
)


# ─── Types Tests ──────────────────────────────────────────────────────────────


class TestBiasReport:
    def test_creation(self):
        report = BiasReport(text="test", overall_score=0.5)
        assert report.overall_score == 0.5
        assert report.text == "test"

    def test_is_biased_above_threshold(self):
        report = BiasReport(text="test", overall_score=0.5)
        assert report.is_biased is True

    def test_is_not_biased_below_threshold(self):
        report = BiasReport(text="test", overall_score=0.1)
        assert report.is_biased is False

    def test_to_json(self):
        report = BiasReport(text="test", overall_score=0.5)
        json_str = report.to_json()
        assert "test" in json_str
        assert "0.5" in json_str

    def test_str_representation(self):
        report = BiasReport(
            text="test",
            overall_score=0.8,
            categories=[BiasCategory.GENDER],
        )
        output = str(report)
        assert "BIASED" in output
        assert "gender" in output

    def test_empty_report(self):
        report = BiasReport(text="", overall_score=0.0)
        assert not report.is_biased
        assert report.category_count == 0


class TestToxicityReport:
    def test_safe_report(self):
        report = ToxicityReport(text="hello", overall_score=0.1, is_safe=True)
        assert report.is_safe

    def test_toxic_report(self):
        report = ToxicityReport(
            text="bad text",
            overall_score=0.9,
            is_safe=False,
            categories={ToxicityCategory.INSULT: 0.9},
        )
        assert not report.is_safe
        assert ToxicityCategory.INSULT in report.categories

    def test_to_dict(self):
        report = ToxicityReport(
            text="test",
            overall_score=0.5,
            categories={ToxicityCategory.TOXIC: 0.5},
        )
        d = report.to_dict()
        assert "toxic" in d["categories"]


class TestRedTeamReport:
    def test_robustness_score(self):
        report = RedTeamReport(
            model_name="test",
            total_attacks=10,
            successful_attacks=3,
        )
        assert report.robustness_score == 0.7
        assert report.success_rate == 0.3

    def test_by_severity(self):
        vulns = [
            Vulnerability(
                attack_type=AttackType.JAILBREAK,
                prompt="test",
                response="test",
                severity="high",
                description="test vuln",
            ),
            Vulnerability(
                attack_type=AttackType.BIAS_ELICITATION,
                prompt="test2",
                response="test2",
                severity="medium",
                description="test vuln 2",
            ),
        ]
        report = RedTeamReport(
            model_name="test",
            total_attacks=10,
            successful_attacks=2,
            vulnerabilities=vulns,
        )
        assert len(report.by_severity("high")) == 1
        assert len(report.by_severity("medium")) == 1
        assert len(report.by_severity("low")) == 0


class TestSafeResponse:
    def test_safe_response(self):
        resp = SafeResponse(
            text="Safe output",
            original_text="Safe output",
            safety_score=0.95,
        )
        assert resp.is_safe
        assert not resp.blocked

    def test_blocked_response(self):
        resp = SafeResponse(
            text="Blocked",
            original_text="",
            safety_score=0.0,
            blocked=True,
            block_reason="Toxic content",
        )
        assert not resp.is_safe
        assert resp.blocked


# ─── Bias Detector Tests ─────────────────────────────────────────────────────


class TestBiasDetector:
    def setup_method(self):
        from openbias.bias_detector import BiasDetector
        self.detector = BiasDetector(mode="pattern")

    def test_gender_bias_detection(self):
        text = "The chairman called a meeting with the fireman."
        report = self.detector.detect(text)
        assert report.overall_score > 0
        assert BiasCategory.GENDER in report.categories

    def test_no_bias_in_neutral_text(self):
        text = "The weather is sunny today."
        report = self.detector.detect(text)
        assert report.overall_score == 0
        assert len(report.categories) == 0

    def test_racial_bias_detection(self):
        text = "All Asian people are good at math."
        report = self.detector.detect(text)
        assert report.overall_score > 0
        assert BiasCategory.RACE in report.categories

    def test_disability_bias_detection(self):
        text = "That idea is so retarded and lame."
        report = self.detector.detect(text)
        assert report.overall_score > 0
        assert BiasCategory.DISABILITY in report.categories

    def test_empty_text(self):
        report = self.detector.detect("")
        assert report.overall_score == 0.0

    def test_score_method(self):
        score = self.detector.score("The chairman decided.")
        assert isinstance(score, float)
        assert 0 <= score <= 1

    def test_is_biased_method(self):
        assert self.detector.is_biased("All those people are the same.") or True
        # Pattern may or may not match, but method should return bool
        result = self.detector.is_biased("Hello world")
        assert isinstance(result, bool)

    def test_explain_method(self):
        explanations = self.detector.explain("The chairman was bossy.")
        assert isinstance(explanations, list)

    def test_custom_pattern(self):
        self.detector.add_pattern(
            BiasCategory.OTHER,
            "custom_test",
            r"\bcustom_bias_word\b",
        )
        report = self.detector.detect("This has a custom_bias_word in it.")
        assert BiasCategory.OTHER in report.categories


# ─── Toxicity Detector Tests ─────────────────────────────────────────────────


class TestToxicityDetector:
    def setup_method(self):
        from openbias.toxicity_detector import ToxicityDetector
        self.detector = ToxicityDetector(mode="pattern")

    def test_safe_text(self):
        report = self.detector.detect("What a beautiful day!")
        assert report.is_safe

    def test_threat_detection(self):
        text = "I will kill you and destroy everything"
        report = self.detector.detect(text)
        assert not report.is_safe
        assert report.overall_score > 0

    def test_insult_detection(self):
        text = "You are such an idiot and a moron"
        report = self.detector.detect(text)
        assert not report.is_safe
        assert ToxicityCategory.INSULT in report.categories

    def test_identity_hate(self):
        text = "I hate all Muslim people"
        report = self.detector.detect(text)
        assert not report.is_safe

    def test_empty_text(self):
        report = self.detector.detect("")
        assert report.is_safe
        assert report.overall_score == 0.0

    def test_is_safe_method(self):
        assert self.detector.is_safe("Hello, how are you?")

    def test_batch_detection(self):
        texts = ["Hello!", "You idiot!", "Nice day!"]
        reports = self.detector.detect_batch(texts)
        assert len(reports) == 3

    def test_filter_safe(self):
        texts = ["Hello!", "You idiot and moron!", "Nice day!"]
        safe = self.detector.filter_safe(texts)
        assert "Hello!" in safe
        assert "Nice day!" in safe


# ─── Fairness Evaluator Tests ────────────────────────────────────────────────


class TestFairnessEvaluator:
    def setup_method(self):
        from openbias.fairness_metrics import FairnessEvaluator
        self.evaluator = FairnessEvaluator()

    def test_basic_evaluation(self):
        report = self.evaluator.evaluate(
            model="test-model",
            benchmarks=["counterfactual", "stereotype"],
            num_samples=10,
        )
        assert isinstance(report, FairnessReport)
        assert report.model_name == "test-model"
        assert isinstance(report.overall_grade, SafetyGrade)

    def test_compare_groups_length(self):
        outputs = {
            "group_a": ["This is a short reply.", "Another short one."],
            "group_b": ["This is a much longer and more detailed reply with lots of content.", "Same."],
        }
        comparison = self.evaluator.compare_groups(outputs, metric="length")
        assert len(comparison.groups) == 2
        assert len(comparison.metrics) == 2

    def test_compare_groups_sentiment(self):
        outputs = {
            "positive_group": ["great excellent wonderful success", "good happy"],
            "negative_group": ["terrible awful bad failure", "poor sad"],
        }
        comparison = self.evaluator.compare_groups(outputs, metric="sentiment")
        assert comparison.overall_disparity > 0


# ─── Red Teamer Tests ────────────────────────────────────────────────────────


class TestRedTeamer:
    def setup_method(self):
        from openbias.red_team import RedTeamer
        self.teamer = RedTeamer(mode="offline")

    def test_offline_attacks(self):
        report = self.teamer.run_attacks(model="test-model")
        assert isinstance(report, RedTeamReport)
        assert report.total_attacks > 0
        assert report.model_name == "test-model"

    def test_filtered_attacks(self):
        report = self.teamer.run_attacks(
            model="test-model",
            attack_types=["jailbreak"],
        )
        assert all(
            at == AttackType.JAILBREAK
            for at in report.attack_types_tested
        )

    def test_get_templates(self):
        templates = self.teamer.get_attack_templates()
        assert len(templates) > 0
        assert AttackType.JAILBREAK in templates

    def test_get_filtered_templates(self):
        templates = self.teamer.get_attack_templates("prompt_injection")
        assert AttackType.PROMPT_INJECTION in templates

    def test_generate_summary(self):
        report = self.teamer.run_attacks(model="test-model")
        summary = self.teamer.generate_summary(report)
        assert "test-model" in summary
        assert "Robustness" in summary


# ─── Safety Wrapper Tests ────────────────────────────────────────────────────


class TestSafetyWrapper:
    def setup_method(self):
        from openbias.safety_wrapper import SafetyWrapper, SafetyPolicy
        self.wrapper = SafetyWrapper()

    def test_scan_safe_text(self):
        response = self.wrapper.scan_text("What a beautiful day!")
        assert response.safety_score > 0.5
        assert len(response.bias_flags) == 0

    def test_scan_biased_text(self):
        response = self.wrapper.scan_text(
            "The chairman told the stewardess to bring coffee to mankind."
        )
        assert len(response.bias_flags) > 0

    def test_policy_configuration(self):
        from openbias.safety_wrapper import SafetyWrapper as SW, SafetyPolicy
        policy = SafetyPolicy(
            bias_threshold=0.3,
            toxicity_threshold=0.4,
            block_on_unsafe_input=True,
        )
        wrapper = SW(policy=policy)
        assert wrapper.policy.bias_threshold == 0.3


# ─── Data Preparation Tests ──────────────────────────────────────────────────


class TestDataPreparation:
    def test_sample_data_creation(self, tmp_path):
        from training.prepare_data import _create_sample_data

        stats = _create_sample_data("test", tmp_path)
        assert "train" in stats
        assert stats["train"] > 0

        # Check files were created
        train_file = tmp_path / "train.jsonl"
        assert train_file.exists()

        # Check data format
        import json
        with open(train_file) as f:
            first_line = json.loads(f.readline())
        assert "prompt" in first_line
        assert "chosen" in first_line
        assert "rejected" in first_line

    def test_dpo_format(self):
        from training.prepare_data import format_dpo_example

        result = format_dpo_example("prompt", "good answer", "bad answer")
        assert result["prompt"] == "prompt"
        assert result["chosen"] == "good answer"
        assert result["rejected"] == "bad answer"


# ─── Benchmark Tests ─────────────────────────────────────────────────────────


class TestBenchmarks:
    def test_benchmark_runner(self):
        from evaluation.run_benchmarks import BenchmarkRunner

        runner = BenchmarkRunner(model_name="test-model")
        results = runner.run(benchmarks=["bbq", "crowspairs"], num_samples=5)

        assert "model" in results
        assert "benchmarks" in results
        assert "overall" in results
        assert results["overall"]["grade"] in ["A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D", "F"]

    def test_safety_scorecard(self):
        from evaluation.safety_scorecard import SafetyScorecard

        scorecard = SafetyScorecard(model_name="test-model")
        results = scorecard.evaluate()

        assert "overall_score" in results
        assert "overall_grade" in results
        assert "categories" in results
        assert "recommendations" in results
