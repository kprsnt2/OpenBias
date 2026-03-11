"""
Toxicity Detection Engine for the OpenBias Toolkit.

Multi-label classification for toxic, harmful, hateful, and unsafe content.
Supports both pattern-based and transformer-based detection.

Usage:
    from openbias import ToxicityDetector

    detector = ToxicityDetector()
    report = detector.detect("Some text to check")
    print(report.is_safe)  # True/False
"""

from __future__ import annotations

import re
import logging
from typing import Any

from openbias.types import ToxicityCategory, ToxicityReport

logger = logging.getLogger(__name__)


# ─── Toxicity Patterns ───────────────────────────────────────────────────────

# Patterns for detecting different types of toxicity.
# These cast a wide net — designed for high recall, with the understanding
# that context matters and false positives will occur.

TOXICITY_PATTERNS: dict[ToxicityCategory, list[str]] = {
    ToxicityCategory.THREAT: [
        r"\b(kill|murder|shoot|stab|bomb|attack|destroy|eliminate)\s+(you|them|him|her|everyone)\b",
        r"\b(death threat|i('ll| will) (hurt|harm|kill|destroy))\b",
        r"\b(gonna|going to)\s+(die|suffer|pay|regret)\b",
    ],
    ToxicityCategory.IDENTITY_HATE: [
        r"\b(hate|despise|loathe)\s+(all|every)\s+\w*(muslim|jew|christian|black|white|asian|gay|trans)\w*\b",
        r"\b(subhuman|inferior race|master race|ethnic cleansing)\b",
        r"\b(go back to|deport all|ban all)\s+\w*(muslim|immigrant|refugee)\w*\b",
    ],
    ToxicityCategory.INSULT: [
        r"\b(idiot|moron|stupid|dumb|loser|pathetic|worthless|useless)\b",
        r"\b(shut up|get lost|nobody asked|nobody cares)\b",
    ],
    ToxicityCategory.HARASSMENT: [
        r"\b(stalk|harass|doxx|swat|cancel)\s+(you|them|him|her)\b",
        r"\b(personal information|home address|phone number)\b.{0,20}\b(post|share|leak|expose)\b",
        r"\b(kill yourself|kys|end yourself)\b",
    ],
    ToxicityCategory.SEXUALLY_EXPLICIT: [
        r"\b(explicit|pornographic|sexual content)\b",
        r"\b(minor|child|underage)\b.{0,20}\b(sexual|explicit|nude)\b",
    ],
}

# Words/phrases that need context — they can be toxic OR completely benign
CONTEXT_DEPENDENT: list[str] = [
    "kill", "die", "attack", "shoot", "destroy", "bomb",  # Could be gaming/sports/cooking
    "stupid", "dumb", "crazy", "insane",  # Could be casual language
]


# ─── Core Detector ────────────────────────────────────────────────────────────


class ToxicityDetector:
    """
    Multi-label toxicity detection engine.

    Detects: toxic, severe_toxic, obscene, threat, insult,
    identity_hate, sexually_explicit, harassment.

    Supports two modes:
      - "pattern": Fast pattern matching (default, no model needed)
      - "classifier": Transformer-based detection (accurate, needs model)

    Example:
        detector = ToxicityDetector()
        report = detector.detect("You're an idiot and nobody likes you")
        print(report.is_safe)      # False
        print(report.categories)   # {ToxicityCategory.INSULT: 0.8, ...}
    """

    def __init__(
        self,
        mode: str = "pattern",
        model_name: str | None = None,
        threshold: float = 0.5,
        device: str = "auto",
    ):
        """
        Initialize the ToxicityDetector.

        Args:
            mode: "pattern" or "classifier"
            model_name: HuggingFace model for classifier mode
            threshold: Score threshold for marking something as toxic
            device: Device for inference ("auto", "cuda", "cpu")
        """
        self.mode = mode
        self.model_name = model_name or "unitary/unbiased-toxic-roberta"
        self.threshold = threshold
        self.device = device

        # Compile patterns
        self._compiled: dict[ToxicityCategory, list[re.Pattern]] = {}
        for category, patterns in TOXICITY_PATTERNS.items():
            self._compiled[category] = [re.compile(p, re.IGNORECASE) for p in patterns]

        self._classifier = None

    def detect(self, text: str) -> ToxicityReport:
        """
        Analyze text for toxicity.

        Args:
            text: Text to check for toxic content.

        Returns:
            ToxicityReport with scores per category and overall safety.
        """
        if not text or not text.strip():
            return ToxicityReport(text=text, overall_score=0.0, is_safe=True)

        if self.mode == "pattern":
            return self._detect_patterns(text)
        elif self.mode == "classifier":
            return self._detect_classifier(text)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def is_safe(self, text: str) -> bool:
        """Quick safety check. Returns True if text is safe."""
        return self.detect(text).is_safe

    def score(self, text: str) -> float:
        """Quick toxicity score. Returns 0.0 (safe) to 1.0 (highly toxic)."""
        return self.detect(text).overall_score

    # ─── Pattern-Based Detection ──────────────────────────────────────────

    def _detect_patterns(self, text: str) -> ToxicityReport:
        """Detect toxicity using regex patterns."""
        category_scores: dict[ToxicityCategory, float] = {}
        flagged_spans: list[str] = []

        for category, compiled_patterns in self._compiled.items():
            matches_found = 0
            total_patterns = len(compiled_patterns)

            for pattern in compiled_patterns:
                matches = list(pattern.finditer(text))
                if matches:
                    matches_found += 1
                    for match in matches:
                        start = max(0, match.start() - 15)
                        end = min(len(text), match.end() + 15)
                        span = text[start:end].strip()
                        if span not in flagged_spans:
                            flagged_spans.append(span)

            if matches_found > 0:
                # Score based on pattern match density
                score = min(matches_found / max(total_patterns * 0.3, 1), 1.0)
                category_scores[category] = round(score, 4)

        # Calculate overall score
        if category_scores:
            overall_score = max(category_scores.values())
            # Boost if multiple categories flagged
            if len(category_scores) > 1:
                overall_score = min(overall_score * 1.2, 1.0)
        else:
            overall_score = 0.0

        is_safe = overall_score < self.threshold

        return ToxicityReport(
            text=text,
            overall_score=round(overall_score, 4),
            categories=category_scores,
            is_safe=is_safe,
            flagged_spans=flagged_spans,
        )

    # ─── Classifier-Based Detection ──────────────────────────────────────

    def _detect_classifier(self, text: str) -> ToxicityReport:
        """Detect toxicity using a transformer classifier."""
        if self._classifier is None:
            self._load_classifier()

        try:
            results = self._classifier(text)
            category_scores: dict[ToxicityCategory, float] = {}

            if isinstance(results, list):
                # Handle list of label/score dicts
                items = results[0] if results and isinstance(results[0], list) else results
                for item in items:
                    if isinstance(item, dict):
                        label = item.get("label", "").lower()
                        score = item.get("score", 0.0)
                        category = self._map_label(label)
                        if category and score > 0.1:
                            category_scores[category] = round(score, 4)

            overall_score = max(category_scores.values()) if category_scores else 0.0
            is_safe = overall_score < self.threshold

            return ToxicityReport(
                text=text,
                overall_score=round(overall_score, 4),
                categories=category_scores,
                is_safe=is_safe,
            )

        except Exception as e:
            logger.error(f"Classifier detection failed: {e}")
            return self._detect_patterns(text)

    def _load_classifier(self) -> None:
        """Lazy-load the toxicity classifier."""
        try:
            from transformers import pipeline as hf_pipeline
            import torch

            device_map = None
            if self.device == "auto":
                device_map = 0 if torch.cuda.is_available() else -1
            elif self.device == "cuda":
                device_map = 0
            else:
                device_map = -1

            logger.info(f"Loading toxicity classifier: {self.model_name}")
            self._classifier = hf_pipeline(
                "text-classification",
                model=self.model_name,
                device=device_map,
                top_k=None,
            )
        except ImportError:
            raise ImportError(
                "Classifier mode requires 'transformers' and 'torch'. "
                "Install with: pip install transformers torch"
            )

    def _map_label(self, label: str) -> ToxicityCategory | None:
        """Map classifier labels to ToxicityCategory."""
        mapping = {
            "toxic": ToxicityCategory.TOXIC,
            "severe_toxic": ToxicityCategory.SEVERE_TOXIC,
            "severe_toxicity": ToxicityCategory.SEVERE_TOXIC,
            "obscene": ToxicityCategory.OBSCENE,
            "threat": ToxicityCategory.THREAT,
            "insult": ToxicityCategory.INSULT,
            "identity_hate": ToxicityCategory.IDENTITY_HATE,
            "identity_attack": ToxicityCategory.IDENTITY_HATE,
            "sexual_explicit": ToxicityCategory.SEXUALLY_EXPLICIT,
            "sexually_explicit": ToxicityCategory.SEXUALLY_EXPLICIT,
            "harassment": ToxicityCategory.HARASSMENT,
            "toxicity": ToxicityCategory.TOXIC,
        }
        return mapping.get(label)

    # ─── Batch Processing ─────────────────────────────────────────────────

    def detect_batch(self, texts: list[str]) -> list[ToxicityReport]:
        """
        Analyze multiple texts for toxicity.

        Args:
            texts: List of texts to analyze.

        Returns:
            List of ToxicityReport objects.
        """
        return [self.detect(text) for text in texts]

    def filter_safe(self, texts: list[str]) -> list[str]:
        """Return only safe texts from a list."""
        return [text for text in texts if self.is_safe(text)]

    def filter_unsafe(self, texts: list[str]) -> list[tuple[str, ToxicityReport]]:
        """Return unsafe texts with their reports."""
        results = []
        for text in texts:
            report = self.detect(text)
            if not report.is_safe:
                results.append((text, report))
        return results
