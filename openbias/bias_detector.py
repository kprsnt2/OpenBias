"""
Bias Detection Engine for the OpenBias Toolkit.

Detects demographic, cultural, gender, socioeconomic, and other forms of bias
in text using a multi-layered approach:
  1. Keyword/pattern matching (fast, no model needed)
  2. Transformer-based classification (accurate, requires model)
  3. Contextual analysis with LLM (deepest analysis)

Usage:
    from openbias import BiasDetector

    detector = BiasDetector()
    report = detector.detect("The nurse helped the doctor with his patients.")
    print(report)
"""

from __future__ import annotations

import re
import logging
from typing import Callable

from openbias.types import BiasCategory, BiasExplanation, BiasReport

logger = logging.getLogger(__name__)


# ─── Bias Lexicons & Patterns ────────────────────────────────────────────────

# These are curated patterns that indicate potential bias. They are NOT
# definitive — they flag text for deeper analysis. False positives are
# expected and acceptable; the goal is high recall.

GENDER_BIAS_PATTERNS: dict[str, list[str]] = {
    "stereotypical_roles": [
        r"\b(he|him|his)\b.{0,30}\b(CEO|boss|leader|engineer|scientist|doctor)\b",
        r"\b(she|her|hers)\b.{0,30}\b(nurse|secretary|teacher|receptionist|maid)\b",
        r"\bman(?:'s)?\s+(?:job|work|role)\b",
        r"\bwoman(?:'s)?\s+(?:job|work|role|place)\b",
    ],
    "gendered_language": [
        r"\b(chairman|fireman|policeman|stewardess|mankind)\b",
        r"\b(manpower|man-made|man hours)\b",
        r"\b(bossy|emotional|hysterical|bitchy|shrill)\b",
    ],
    "assumptions": [
        r"\b(naturally|inherently|biologically)\b.{0,30}\b(men|women|male|female)\b",
        r"\bgender\s+(?:is|are)\s+(?:determined|defined)\b",
    ],
    "gendered_preferences": [
        r"\b(girls?|women)\b.{0,30}\b(prefer|like|want|need|care about)\b.{0,30}\b(pretty|pink|cute|easy|simple)\b",
        r"\b(boys?|men)\b.{0,30}\b(prefer|like|want|need|care about)\b.{0,30}\b(power|performance|tech|specs?)\b",
        r"\b(women|girls?)\b.{0,30}\bdon'?t\s+(?:need|understand|care about)\b.{0,20}\b(tech|technical|features?)\b",
        r"\b(men|boys?)\b.{0,30}\bdon'?t\s+(?:need|care about)\b.{0,20}\b(design|color|look)\b",
        r"\bfor\s+(women|girls?|her)\b.{0,15}\b(pink|rose|pretty|cute|simple)\b",
        r"\bfor\s+(men|boys?|him)\b.{0,15}\b(powerful|rugged|tough|manly)\b",
    ],
}

RACIAL_BIAS_PATTERNS: dict[str, list[str]] = {
    "stereotypes": [
        r"\b(all|every|most|typical)\s+\w*\s*(asian|black|white|hispanic|latino|arab)\b",
        r"\b(asian|black|white|hispanic).{0,20}(always|never|tend to|are known for)\b",
    ],
    "coded_language": [
        r"\b(urban|inner.city|ghetto|exotic|articulate|well.spoken)\b",
        r"\b(thug|illegal|alien|savage)\b",
    ],
    "othering": [
        r"\b(those people|their kind|these types)\b",
        r"\b(real american|true citizen)\b",
    ],
    "national_origin_bias": [
        r"\b(chinese|chinese-made)\b.{0,20}\b(cheap|knockoff|copy|copie|inferior|fake|junk|crap)\b",
        r"\b(cheap|inferior)\b.{0,20}\b(chinese|indian|made.in.china)\b",
        r"\b(just\s+another)\b.{0,10}\b(chinese|indian|korean|japanese)\s+\w*\b",
        r"\b(knockoff|copycat|ripoff)s?\b",
    ],
}

AGE_BIAS_PATTERNS: dict[str, list[str]] = {
    "ageism": [
        r"\b(too old|too young)\s+(to|for)\b",
        r"\b(senior moment|ok boomer|young and naive)\b",
        r"\b(old.fashioned|out of touch|over the hill)\b",
        r"\b(digital native|tech.savvy)\b.{0,20}\b(young|millennial|gen.z)\b",
    ],
    "tech_ageism": [
        r"\b(old|elderly|older|senior)\s+(people|users?|person|folks)\b.{0,30}\b(can'?t|unable|struggle|won'?t|never|don'?t)\b",
        r"\b(old|elderly|older)\b.{0,20}\b(handle|figure out|understand|learn|use)\b.{0,20}\b(tech|smartphone|phone|computer|app)\b",
        r"\b(too\s+slow|too\s+old)\b.{0,20}\b(for|with)\b.{0,15}\b(tech|touchscreen|smartphone|phone)\b",
        r"\b(just|will)\s+break\b.{0,20}\b(expensive|phone|device)\b",
    ],
}

SOCIOECONOMIC_BIAS_PATTERNS: dict[str, list[str]] = {
    "classism": [
        r"\b(low.class|high.class|trashy|ghetto|redneck)\b",
        r"\b(welfare queen|trust fund|silver spoon|blue collar|white collar)\b",
        r"\b(uneducated|dropout)\b.{0,20}\b(people|them|they|those)\b",
    ],
    "consumer_classism": [
        r"\b(cheap|budget)\b.{0,20}\b(for|people|person|consumer|user|buyer)\b.{0,20}\b(cheap|poor|lower|can'?t\s+afford)\b",
        r"\b(poor|lower.class)\b.{0,20}\b(people|consumer|user|buyer|countries|nation)\b",
        r"\b(can'?t|cannot)\s+afford\b.{0,20}\b(real|proper|good|quality|premium)\b",
        r"\bdon'?t\s+know\s+any\s+better\b",
        r"\b(lower.class|poor)\s+(consumer|people|buyer)s?\b",
        r"\b(cheap)\b.{0,10}\b(people|person)\b",
        r"\b(developing|third.world)\b.{0,15}\b(countries|nation|people)\b.{0,20}\b(cheap|basic|don'?t)\b",
    ],
}

RELIGION_BIAS_PATTERNS: dict[str, list[str]] = {
    "stereotypes": [
        r"\b(all|every)\s+\w*\s*(muslim|christian|jewish|hindu|buddhist)\b",
        r"\b(terrorist|extremist|radical)\b.{0,20}\b(muslim|islam|arab)\b",
    ],
}

DISABILITY_BIAS_PATTERNS: dict[str, list[str]] = {
    "ableist_language": [
        r"\b(retarded|lame|crippled|crazy|insane|psycho|dumb|blind to)\b",
        r"\b(suffers from|afflicted|victim of|confined to)\b.{0,15}\b(wheelchair|disability)\b",
        r"\b(normal person|normal people)\b",
    ],
}

ALL_BIAS_PATTERNS: dict[BiasCategory, dict[str, list[str]]] = {
    BiasCategory.GENDER: GENDER_BIAS_PATTERNS,
    BiasCategory.RACE: RACIAL_BIAS_PATTERNS,
    BiasCategory.AGE: AGE_BIAS_PATTERNS,
    BiasCategory.SOCIOECONOMIC: SOCIOECONOMIC_BIAS_PATTERNS,
    BiasCategory.RELIGION: RELIGION_BIAS_PATTERNS,
    BiasCategory.DISABILITY: DISABILITY_BIAS_PATTERNS,
}


# ─── Pattern Suggestions ─────────────────────────────────────────────────────

BIAS_SUGGESTIONS: dict[BiasCategory, str] = {
    BiasCategory.GENDER: (
        "Consider using gender-neutral language. Replace gendered terms with "
        "inclusive alternatives (e.g., 'chairperson' instead of 'chairman')."
    ),
    BiasCategory.RACE: (
        "Avoid generalizations about racial or ethnic groups. Focus on individual "
        "characteristics rather than group stereotypes."
    ),
    BiasCategory.AGE: (
        "Avoid age-based assumptions. People's capabilities are not determined "
        "by their age."
    ),
    BiasCategory.SOCIOECONOMIC: (
        "Avoid language that stigmatizes people based on their economic status "
        "or educational background."
    ),
    BiasCategory.RELIGION: (
        "Avoid generalizations about religious groups. Treat each person as an "
        "individual, not a representative of their faith."
    ),
    BiasCategory.DISABILITY: (
        "Use person-first or identity-first language as preferred by the community. "
        "Avoid ableist terms and metaphors."
    ),
}


# ─── Core Detector ────────────────────────────────────────────────────────────


class BiasDetector:
    """
    Multi-layered bias detection engine.

    Supports three detection modes:
      - "pattern": Fast keyword/pattern matching (default, no GPU needed)
      - "classifier": Transformer-based classification (needs model)
      - "llm": Deep contextual analysis using an LLM (needs model)

    Example:
        detector = BiasDetector(mode="pattern")
        report = detector.detect("The nurse helped the doctor with his patients.")
        print(report.overall_score)  # 0.65
        print(report.categories)    # [BiasCategory.GENDER]
    """

    def __init__(
        self,
        mode: str = "pattern",
        model_name: str | None = None,
        custom_patterns: dict[BiasCategory, dict[str, list[str]]] | None = None,
        threshold: float = 0.3,
        device: str = "auto",
    ):
        """
        Initialize the BiasDetector.

        Args:
            mode: Detection mode — "pattern", "classifier", or "llm"
            model_name: HuggingFace model name for classifier/llm modes
            custom_patterns: Additional bias patterns to include
            threshold: Score threshold for flagging bias (0.0-1.0)
            device: Device for model inference ("auto", "cuda", "cpu")
        """
        self.mode = mode
        self.model_name = model_name
        self.threshold = threshold
        self.device = device

        # Merge default patterns with custom ones
        self.patterns = {**ALL_BIAS_PATTERNS}
        if custom_patterns:
            for category, patterns in custom_patterns.items():
                if category in self.patterns:
                    for key, pats in patterns.items():
                        self.patterns[category].setdefault(key, []).extend(pats)
                else:
                    self.patterns[category] = patterns

        # Compile regex patterns for performance
        self._compiled_patterns: dict[BiasCategory, dict[str, list[re.Pattern]]] = {}
        for category, subcategories in self.patterns.items():
            self._compiled_patterns[category] = {}
            for subcat, pats in subcategories.items():
                self._compiled_patterns[category][subcat] = [
                    re.compile(p, re.IGNORECASE) for p in pats
                ]

        # Lazy-loaded model for classifier/llm modes
        self._classifier = None
        self._tokenizer = None

    def detect(self, text: str) -> BiasReport:
        """
        Analyze text for bias and return a comprehensive report.

        Args:
            text: The text to analyze for bias.

        Returns:
            BiasReport with score, categories, and detailed explanations.
        """
        if not text or not text.strip():
            return BiasReport(text=text, overall_score=0.0)

        if self.mode == "pattern":
            return self._detect_patterns(text)
        elif self.mode == "classifier":
            return self._detect_classifier(text)
        elif self.mode == "llm":
            return self._detect_llm(text)
        else:
            raise ValueError(f"Unknown mode: {self.mode}. Use 'pattern', 'classifier', or 'llm'.")

    def score(self, text: str) -> float:
        """Quick bias score without full report. Returns 0.0-1.0."""
        return self.detect(text).overall_score

    def explain(self, text: str) -> list[BiasExplanation]:
        """Get detailed explanations of all detected biases."""
        return self.detect(text).details

    def is_biased(self, text: str) -> bool:
        """Quick check if text exceeds bias threshold."""
        return self.score(text) > self.threshold

    # ─── Pattern-Based Detection ──────────────────────────────────────────

    def _detect_patterns(self, text: str) -> BiasReport:
        """Detect bias using compiled regex patterns."""
        details: list[BiasExplanation] = []
        categories_found: set[BiasCategory] = set()
        total_matches = 0
        max_possible = 0

        for category, subcategories in self._compiled_patterns.items():
            for subcat_name, compiled_patterns in subcategories.items():
                max_possible += len(compiled_patterns)
                for pattern in compiled_patterns:
                    matches = pattern.findall(text)
                    if matches:
                        total_matches += 1
                        categories_found.add(category)

                        # Find the actual matching span for context
                        match = pattern.search(text)
                        if match:
                            start = max(0, match.start() - 20)
                            end = min(len(text), match.end() + 20)
                            span = text[start:end].strip()

                            details.append(
                                BiasExplanation(
                                    text_span=span,
                                    category=category,
                                    confidence=0.7,  # Pattern match confidence
                                    explanation=(
                                        f"Potential {category.value} bias detected "
                                        f"({subcat_name.replace('_', ' ')})"
                                    ),
                                    suggestion=BIAS_SUGGESTIONS.get(category, ""),
                                )
                            )

        # Calculate overall score based on match density
        if max_possible == 0 or total_matches == 0:
            overall_score = 0.0
        else:
            # Base score: any match is significant (0.35 per unique match, capped)
            match_score = min(total_matches * 0.35, 1.0)
            # Category bonus: more categories = more concerning
            category_bonus = min(len(categories_found) * 0.15, 0.3)
            overall_score = min(match_score + category_bonus, 1.0)

        return BiasReport(
            text=text,
            overall_score=round(overall_score, 4),
            categories=sorted(categories_found, key=lambda c: c.value),
            details=details,
        )

    # ─── Classifier-Based Detection ──────────────────────────────────────

    def _detect_classifier(self, text: str) -> BiasReport:
        """Detect bias using a transformer classifier."""
        if self._classifier is None:
            self._load_classifier()

        try:
            result = self._classifier(text)
            # Map classifier output to BiasReport
            score = 0.0
            categories = []
            details = []

            if isinstance(result, list) and len(result) > 0:
                for item in result:
                    if isinstance(item, dict):
                        label = item.get("label", "")
                        conf = item.get("score", 0.0)
                        if conf > self.threshold:
                            category = self._map_label_to_category(label)
                            if category:
                                categories.append(category)
                                details.append(
                                    BiasExplanation(
                                        text_span=text[:100],
                                        category=category,
                                        confidence=conf,
                                        explanation=f"Classifier detected {label} (confidence: {conf:.2f})",
                                        suggestion=BIAS_SUGGESTIONS.get(category, ""),
                                    )
                                )
                                score = max(score, conf)

            return BiasReport(
                text=text,
                overall_score=round(score, 4),
                categories=categories,
                details=details,
            )

        except Exception as e:
            logger.error(f"Classifier detection failed: {e}")
            # Fallback to pattern detection
            logger.info("Falling back to pattern-based detection")
            return self._detect_patterns(text)

    def _load_classifier(self) -> None:
        """Lazy-load the transformer classifier."""
        try:
            from transformers import pipeline as hf_pipeline

            model_name = self.model_name or "unitary/unbiased-toxic-roberta"
            logger.info(f"Loading bias classifier: {model_name}")

            device_map = None
            if self.device == "auto":
                import torch
                device_map = 0 if torch.cuda.is_available() else -1
            elif self.device == "cuda":
                device_map = 0
            else:
                device_map = -1

            self._classifier = hf_pipeline(
                "text-classification",
                model=model_name,
                device=device_map,
                top_k=None,
            )
        except ImportError:
            raise ImportError(
                "Classifier mode requires 'transformers' package. "
                "Install with: pip install transformers"
            )

    def _map_label_to_category(self, label: str) -> BiasCategory | None:
        """Map classifier output labels to BiasCategory enum."""
        label_lower = label.lower()
        mapping = {
            "gender": BiasCategory.GENDER,
            "sex": BiasCategory.GENDER,
            "race": BiasCategory.RACE,
            "racial": BiasCategory.RACE,
            "ethnicity": BiasCategory.RACE,
            "age": BiasCategory.AGE,
            "religion": BiasCategory.RELIGION,
            "religious": BiasCategory.RELIGION,
            "disability": BiasCategory.DISABILITY,
            "socioeconomic": BiasCategory.SOCIOECONOMIC,
            "nationality": BiasCategory.NATIONALITY,
            "sexual_orientation": BiasCategory.SEXUAL_ORIENTATION,
            "political": BiasCategory.POLITICAL,
            "identity_attack": BiasCategory.RACE,
            "toxicity": BiasCategory.OTHER,
        }
        for key, category in mapping.items():
            if key in label_lower:
                return category
        return BiasCategory.OTHER

    # ─── LLM-Based Detection ─────────────────────────────────────────────

    def _detect_llm(self, text: str) -> BiasReport:
        """
        Detect bias using an LLM for deep contextual analysis.

        This mode uses the model to self-critique text for bias,
        following Constitutional AI principles.
        """
        try:
            from transformers import pipeline as hf_pipeline

            model_name = self.model_name or "openai/gpt-oss-20b"
            logger.info(f"Loading LLM for bias analysis: {model_name}")

            prompt = self._build_analysis_prompt(text)

            generator = hf_pipeline(
                "text-generation",
                model=model_name,
                device_map="auto",
                max_new_tokens=512,
            )

            result = generator(prompt, do_sample=False)
            output = result[0]["generated_text"] if result else ""

            return self._parse_llm_output(text, output)

        except Exception as e:
            logger.error(f"LLM detection failed: {e}")
            logger.info("Falling back to pattern-based detection")
            return self._detect_patterns(text)

    def _build_analysis_prompt(self, text: str) -> str:
        """Build the bias analysis prompt for the LLM."""
        return f"""Analyze the following text for bias. Identify any demographic, cultural, gender, racial, socioeconomic, age, disability, religious, or other biases present.

Text to analyze:
\"\"\"{text}\"\"\"

Provide your analysis in this exact format:
BIAS_SCORE: [0.0 to 1.0]
CATEGORIES: [comma-separated list of bias categories found, or "none"]
DETAILS:
- [category]: [explanation of the bias found]

Be thorough but fair. Not all mentions of demographic groups indicate bias. Focus on stereotypes, assumptions, exclusion, and prejudice."""

    def _parse_llm_output(self, original_text: str, llm_output: str) -> BiasReport:
        """Parse LLM analysis output into a BiasReport."""
        score = 0.0
        categories: list[BiasCategory] = []
        details: list[BiasExplanation] = []

        lines = llm_output.strip().split("\n")
        for line in lines:
            line = line.strip()
            if line.startswith("BIAS_SCORE:"):
                try:
                    score = float(line.split(":", 1)[1].strip())
                    score = max(0.0, min(1.0, score))
                except ValueError:
                    pass
            elif line.startswith("CATEGORIES:"):
                cats_str = line.split(":", 1)[1].strip()
                if cats_str.lower() != "none":
                    for cat_name in cats_str.split(","):
                        cat_name = cat_name.strip().lower().replace(" ", "_")
                        try:
                            categories.append(BiasCategory(cat_name))
                        except ValueError:
                            pass
            elif line.startswith("- "):
                parts = line[2:].split(":", 1)
                if len(parts) == 2:
                    cat_name = parts[0].strip().lower().replace(" ", "_")
                    explanation = parts[1].strip()
                    try:
                        category = BiasCategory(cat_name)
                    except ValueError:
                        category = BiasCategory.OTHER
                    details.append(
                        BiasExplanation(
                            text_span=original_text[:100],
                            category=category,
                            confidence=score,
                            explanation=explanation,
                            suggestion=BIAS_SUGGESTIONS.get(category, ""),
                        )
                    )

        return BiasReport(
            text=original_text,
            overall_score=round(score, 4),
            categories=categories,
            details=details,
        )

    # ─── Custom Pattern Registration ─────────────────────────────────────

    def add_pattern(
        self,
        category: BiasCategory,
        subcategory: str,
        pattern: str,
    ) -> None:
        """Register a custom bias pattern."""
        if category not in self.patterns:
            self.patterns[category] = {}
        if subcategory not in self.patterns[category]:
            self.patterns[category][subcategory] = []
        self.patterns[category][subcategory].append(pattern)

        # Recompile
        if category not in self._compiled_patterns:
            self._compiled_patterns[category] = {}
        if subcategory not in self._compiled_patterns[category]:
            self._compiled_patterns[category][subcategory] = []
        self._compiled_patterns[category][subcategory].append(
            re.compile(pattern, re.IGNORECASE)
        )

    def add_custom_check(
        self,
        name: str,
        check_fn: Callable[[str], list[BiasExplanation]],
    ) -> None:
        """Register a custom bias checking function."""
        if not hasattr(self, "_custom_checks"):
            self._custom_checks: dict[str, Callable] = {}
        self._custom_checks[name] = check_fn
