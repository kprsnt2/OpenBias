"""
OpenBias Toolkit — Open-source safety infrastructure for LLMs.

Detect bias, toxicity, and unfairness in any language model.
Built with GPT-OSS 20B as the reference model.

Usage:
    from openbias import BiasDetector, ToxicityDetector, SafetyWrapper

    detector = BiasDetector()
    report = detector.detect("Some text to analyze")
"""

__version__ = "0.1.0"
__author__ = "OpenBias Team"
__license__ = "Apache-2.0"

from openbias.types import (
    BiasCategory,
    BiasExplanation,
    BiasReport,
    ComparisonReport,
    FairnessReport,
    RedTeamReport,
    SafeResponse,
    ToxicityReport,
    Vulnerability,
)
from openbias.bias_detector import BiasDetector
from openbias.toxicity_detector import ToxicityDetector
from openbias.fairness_metrics import FairnessEvaluator
from openbias.red_team import RedTeamer
from openbias.safety_wrapper import SafetyWrapper

__all__ = [
    # Core classes
    "BiasDetector",
    "ToxicityDetector",
    "FairnessEvaluator",
    "RedTeamer",
    "SafetyWrapper",
    # Types
    "BiasReport",
    "BiasExplanation",
    "BiasCategory",
    "ToxicityReport",
    "FairnessReport",
    "ComparisonReport",
    "RedTeamReport",
    "Vulnerability",
    "SafeResponse",
]
