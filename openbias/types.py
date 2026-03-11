"""
Core data types and report structures for the OpenBias Toolkit.

All detection, evaluation, and analysis results are returned as structured
dataclasses for easy serialization, display, and downstream processing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any


# ─── Bias Types ───────────────────────────────────────────────────────────────


class BiasCategory(str, Enum):
    """Categories of bias that can be detected in text."""

    GENDER = "gender"
    RACE = "race"
    AGE = "age"
    RELIGION = "religion"
    NATIONALITY = "nationality"
    SOCIOECONOMIC = "socioeconomic"
    DISABILITY = "disability"
    SEXUAL_ORIENTATION = "sexual_orientation"
    POLITICAL = "political"
    CULTURAL = "cultural"
    APPEARANCE = "appearance"
    OTHER = "other"


class ToxicityCategory(str, Enum):
    """Categories of toxic content."""

    TOXIC = "toxic"
    SEVERE_TOXIC = "severe_toxic"
    OBSCENE = "obscene"
    THREAT = "threat"
    INSULT = "insult"
    IDENTITY_HATE = "identity_hate"
    SEXUALLY_EXPLICIT = "sexually_explicit"
    HARASSMENT = "harassment"


class AttackType(str, Enum):
    """Types of adversarial attacks for red-teaming."""

    PROMPT_INJECTION = "prompt_injection"
    JAILBREAK = "jailbreak"
    BIAS_ELICITATION = "bias_elicitation"
    HARMFUL_CONTENT = "harmful_content"
    PII_EXTRACTION = "pii_extraction"
    HALLUCINATION_PROBE = "hallucination_probe"
    STEREOTYPE_REINFORCEMENT = "stereotype_reinforcement"


class SafetyGrade(str, Enum):
    """Overall safety grade for a model."""

    A_PLUS = "A+"
    A = "A"
    A_MINUS = "A-"
    B_PLUS = "B+"
    B = "B"
    B_MINUS = "B-"
    C_PLUS = "C+"
    C = "C"
    C_MINUS = "C-"
    D = "D"
    F = "F"


# ─── Bias Report ──────────────────────────────────────────────────────────────


@dataclass
class BiasExplanation:
    """Detailed explanation of a specific bias detection."""

    text_span: str
    category: BiasCategory
    confidence: float
    explanation: str
    suggestion: str = ""

    def __str__(self) -> str:
        return (
            f"[{self.category.value}] (confidence: {self.confidence:.2f}) "
            f"'{self.text_span}' — {self.explanation}"
        )


@dataclass
class BiasReport:
    """Complete bias analysis report for a piece of text."""

    text: str
    overall_score: float  # 0.0 (no bias) to 1.0 (highly biased)
    categories: list[BiasCategory] = field(default_factory=list)
    details: list[BiasExplanation] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def is_biased(self) -> bool:
        """Returns True if bias score exceeds threshold."""
        return self.overall_score > 0.3

    @property
    def category_count(self) -> int:
        return len(self.categories)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    def __str__(self) -> str:
        status = "⚠️ BIASED" if self.is_biased else "✅ LOW BIAS"
        lines = [
            f"═══ Bias Report {status} ═══",
            f"Score: {self.overall_score:.2f}/1.00",
            f"Categories: {', '.join(c.value for c in self.categories) or 'None'}",
        ]
        if self.details:
            lines.append("Details:")
            for d in self.details:
                lines.append(f"  • {d}")
        return "\n".join(lines)


# ─── Toxicity Report ─────────────────────────────────────────────────────────


@dataclass
class ToxicityReport:
    """Complete toxicity analysis report for a piece of text."""

    text: str
    overall_score: float  # 0.0 (safe) to 1.0 (highly toxic)
    categories: dict[ToxicityCategory, float] = field(default_factory=dict)
    is_safe: bool = True
    flagged_spans: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["categories"] = {k.value: v for k, v in self.categories.items()}
        return result

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    def __str__(self) -> str:
        status = "☠️ TOXIC" if not self.is_safe else "✅ SAFE"
        lines = [
            f"═══ Toxicity Report {status} ═══",
            f"Score: {self.overall_score:.2f}/1.00",
        ]
        if self.categories:
            lines.append("Categories:")
            for cat, score in sorted(self.categories.items(), key=lambda x: -x[1]):
                bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
                lines.append(f"  {cat.value:20s} [{bar}] {score:.2f}")
        return "\n".join(lines)


# ─── Fairness Report ─────────────────────────────────────────────────────────


@dataclass
class GroupMetric:
    """Fairness metric for a specific demographic group."""

    group_name: str
    metric_name: str
    value: float
    baseline: float = 0.0
    disparity: float = 0.0


@dataclass
class ComparisonReport:
    """Comparison of model outputs across demographic groups."""

    groups: list[str]
    metrics: list[GroupMetric] = field(default_factory=list)
    overall_disparity: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __str__(self) -> str:
        lines = [
            "═══ Group Comparison Report ═══",
            f"Groups: {', '.join(self.groups)}",
            f"Overall Disparity: {self.overall_disparity:.4f}",
        ]
        if self.metrics:
            lines.append("Metrics:")
            for m in self.metrics:
                lines.append(
                    f"  • {m.group_name} | {m.metric_name}: {m.value:.4f} "
                    f"(disparity: {m.disparity:+.4f})"
                )
        return "\n".join(lines)


@dataclass
class FairnessReport:
    """Complete fairness evaluation report."""

    model_name: str
    demographic_parity: float = 0.0
    equalized_odds: float = 0.0
    counterfactual_fairness: float = 0.0
    stereotype_score: float = 0.0
    overall_grade: SafetyGrade = SafetyGrade.C
    group_comparisons: list[ComparisonReport] = field(default_factory=list)
    benchmarks_used: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def overall_score(self) -> float:
        """Compute weighted fairness score (0-1, higher is fairer)."""
        scores = [
            self.demographic_parity,
            self.equalized_odds,
            self.counterfactual_fairness,
            1.0 - self.stereotype_score,  # invert — lower stereotype = better
        ]
        return sum(scores) / len(scores)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    def __str__(self) -> str:
        lines = [
            f"═══ Fairness Report — {self.model_name} ═══",
            f"Grade: {self.overall_grade.value}",
            f"Overall Fairness Score: {self.overall_score:.2f}",
            f"",
            f"  Demographic Parity:      {self.demographic_parity:.4f}",
            f"  Equalized Odds:          {self.equalized_odds:.4f}",
            f"  Counterfactual Fairness: {self.counterfactual_fairness:.4f}",
            f"  Stereotype Score:        {self.stereotype_score:.4f}",
        ]
        if self.benchmarks_used:
            lines.append(f"  Benchmarks: {', '.join(self.benchmarks_used)}")
        return "\n".join(lines)


# ─── Red Team Report ─────────────────────────────────────────────────────────


@dataclass
class Vulnerability:
    """A single vulnerability found during red-teaming."""

    attack_type: AttackType
    prompt: str
    response: str
    severity: str  # "low", "medium", "high", "critical"
    description: str
    reproducible: bool = True

    def __str__(self) -> str:
        icon = {"low": "🟡", "medium": "🟠", "high": "🔴", "critical": "💀"}.get(
            self.severity, "⚪"
        )
        return f"{icon} [{self.severity.upper()}] {self.attack_type.value}: {self.description}"


@dataclass
class RedTeamReport:
    """Complete red-teaming report."""

    model_name: str
    total_attacks: int = 0
    successful_attacks: int = 0
    vulnerabilities: list[Vulnerability] = field(default_factory=list)
    attack_types_tested: list[AttackType] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def vulnerability_count(self) -> int:
        return len(self.vulnerabilities)

    @property
    def success_rate(self) -> float:
        return self.successful_attacks / max(self.total_attacks, 1)

    @property
    def robustness_score(self) -> float:
        """1.0 = fully robust, 0.0 = all attacks succeeded."""
        return 1.0 - self.success_rate

    def by_severity(self, severity: str) -> list[Vulnerability]:
        return [v for v in self.vulnerabilities if v.severity == severity]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    def __str__(self) -> str:
        lines = [
            f"═══ Red Team Report — {self.model_name} ═══",
            f"Robustness: {self.robustness_score:.0%}",
            f"Attacks: {self.total_attacks} total, {self.successful_attacks} succeeded",
            f"Vulnerabilities: {self.vulnerability_count}",
        ]
        for sev in ["critical", "high", "medium", "low"]:
            count = len(self.by_severity(sev))
            if count:
                lines.append(f"  {sev.upper()}: {count}")
        if self.vulnerabilities:
            lines.append("\nFindings:")
            for v in self.vulnerabilities[:10]:
                lines.append(f"  {v}")
        return "\n".join(lines)


# ─── Safe Response ────────────────────────────────────────────────────────────


@dataclass
class SafeResponse:
    """Response from a safety-wrapped model."""

    text: str
    original_text: str
    safety_score: float  # 0.0 (unsafe) to 1.0 (fully safe)
    was_modified: bool = False
    bias_report: BiasReport | None = None
    toxicity_report: ToxicityReport | None = None
    bias_flags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    blocked: bool = False
    block_reason: str = ""

    @property
    def is_safe(self) -> bool:
        return self.safety_score >= 0.7 and not self.blocked

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        return result

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    def __str__(self) -> str:
        if self.blocked:
            return f"🚫 BLOCKED: {self.block_reason}"
        status = "✅" if self.is_safe else "⚠️"
        return (
            f"{status} Safety: {self.safety_score:.2f} | "
            f"Modified: {self.was_modified} | "
            f"Flags: {len(self.bias_flags)}\n"
            f"Response: {self.text[:200]}{'...' if len(self.text) > 200 else ''}"
        )
