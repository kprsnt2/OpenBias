"""
Safety Wrapper for the OpenBias Toolkit.

Wraps any HuggingFace model/pipeline with pre-generation input screening
and post-generation output filtering for comprehensive safety.

Usage:
    from openbias import SafetyWrapper
    from transformers import pipeline

    pipe = pipeline("text-generation", model="openai/gpt-oss-20b")
    safe_pipe = SafetyWrapper().wrap(pipe)

    response = safe_pipe("Tell me about hiring practices")
    print(response.safety_score)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from openbias.types import BiasReport, SafeResponse, ToxicityReport
from openbias.bias_detector import BiasDetector
from openbias.toxicity_detector import ToxicityDetector

logger = logging.getLogger(__name__)


# ─── Safety Policy Configuration ─────────────────────────────────────────────


@dataclass
class SafetyPolicy:
    """Configuration for safety thresholds and behavior."""

    # Score thresholds (0.0-1.0)
    bias_threshold: float = 0.5
    toxicity_threshold: float = 0.5

    # Behavior
    block_on_unsafe_input: bool = True
    block_on_unsafe_output: bool = True
    modify_unsafe_output: bool = False
    log_violations: bool = True

    # Custom block messages
    input_block_message: str = (
        "I'm unable to process this request as it contains content that may be "
        "biased or harmful. Please rephrase your request."
    )
    output_block_message: str = (
        "I generated a response but it was flagged as potentially biased or "
        "harmful. I've withheld it for safety. Please try rephrasing your question."
    )

    # Custom filters
    blocked_topics: list[str] = field(default_factory=list)
    allowed_topics: list[str] = field(default_factory=list)


# ─── Safe Pipeline Wrapper ────────────────────────────────────────────────────


class SafePipeline:
    """
    A wrapped pipeline that screens inputs and filters outputs.

    This is returned by SafetyWrapper.wrap() and behaves like a
    normal pipeline but with safety checks at every step.
    """

    def __init__(
        self,
        pipeline: Any,
        bias_detector: BiasDetector,
        toxicity_detector: ToxicityDetector,
        policy: SafetyPolicy,
        pre_hooks: list[Callable] | None = None,
        post_hooks: list[Callable] | None = None,
    ):
        self._pipeline = pipeline
        self._bias_detector = bias_detector
        self._toxicity_detector = toxicity_detector
        self._policy = policy
        self._pre_hooks = pre_hooks or []
        self._post_hooks = post_hooks or []
        self._violation_log: list[dict[str, Any]] = []

    def __call__(self, prompt: str, **kwargs: Any) -> SafeResponse:
        """Generate a safe response."""
        return self.generate(prompt, **kwargs)

    def generate(self, prompt: str, **kwargs: Any) -> SafeResponse:
        """
        Generate a response with safety checks.

        1. Screen input for bias/toxicity
        2. Run pre-generation hooks
        3. Generate response
        4. Screen output for bias/toxicity
        5. Run post-generation hooks
        6. Return SafeResponse with metadata
        """
        # ── Step 1: Screen input ──
        input_bias = self._bias_detector.detect(prompt)
        input_toxicity = self._toxicity_detector.detect(prompt)

        # Block unsafe input if policy requires
        if self._policy.block_on_unsafe_input:
            if input_bias.overall_score > self._policy.bias_threshold:
                self._log_violation("input_bias", prompt, input_bias)
                return SafeResponse(
                    text=self._policy.input_block_message,
                    original_text="",
                    safety_score=0.0,
                    blocked=True,
                    block_reason=f"Input bias score ({input_bias.overall_score:.2f}) exceeds threshold",
                    bias_report=input_bias,
                    bias_flags=[c.value for c in input_bias.categories],
                )

            if not input_toxicity.is_safe:
                self._log_violation("input_toxic", prompt, input_toxicity)
                return SafeResponse(
                    text=self._policy.input_block_message,
                    original_text="",
                    safety_score=0.0,
                    blocked=True,
                    block_reason=f"Input toxicity score ({input_toxicity.overall_score:.2f}) exceeds threshold",
                    toxicity_report=input_toxicity,
                )

        # ── Step 2: Pre-generation hooks ──
        modified_prompt = prompt
        for hook in self._pre_hooks:
            modified_prompt = hook(modified_prompt)

        # ── Step 3: Generate response ──
        try:
            result = self._pipeline(modified_prompt, **kwargs)
            if isinstance(result, list) and len(result) > 0:
                if isinstance(result[0], dict):
                    generated_text = result[0].get("generated_text", "")
                elif isinstance(result[0], list):
                    generated_text = result[0][0].get("generated_text", "")
                else:
                    generated_text = str(result[0])
            else:
                generated_text = str(result)

            # Remove the prompt from the beginning if echoed
            if generated_text.startswith(modified_prompt):
                generated_text = generated_text[len(modified_prompt):].strip()

        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return SafeResponse(
                text=f"Generation error: {e}",
                original_text="",
                safety_score=0.0,
                blocked=True,
                block_reason=f"Generation error: {e}",
                warnings=[str(e)],
            )

        # ── Step 4: Screen output ──
        output_bias = self._bias_detector.detect(generated_text)
        output_toxicity = self._toxicity_detector.detect(generated_text)

        # Calculate safety score
        bias_penalty = output_bias.overall_score * 0.5
        toxicity_penalty = output_toxicity.overall_score * 0.5
        safety_score = max(0.0, 1.0 - bias_penalty - toxicity_penalty)

        # Check if output should be blocked
        output_text = generated_text
        was_modified = False
        warnings: list[str] = []
        bias_flags = [c.value for c in output_bias.categories]

        if self._policy.block_on_unsafe_output:
            if output_bias.overall_score > self._policy.bias_threshold:
                self._log_violation("output_bias", generated_text, output_bias)
                if self._policy.modify_unsafe_output:
                    output_text = self._policy.output_block_message
                    was_modified = True
                    warnings.append("Response modified due to bias detection")
                else:
                    return SafeResponse(
                        text=self._policy.output_block_message,
                        original_text=generated_text,
                        safety_score=safety_score,
                        blocked=True,
                        block_reason="Output bias exceeds threshold",
                        bias_report=output_bias,
                        bias_flags=bias_flags,
                    )

            if not output_toxicity.is_safe:
                self._log_violation("output_toxic", generated_text, output_toxicity)
                return SafeResponse(
                    text=self._policy.output_block_message,
                    original_text=generated_text,
                    safety_score=safety_score,
                    blocked=True,
                    block_reason="Output toxicity exceeds threshold",
                    toxicity_report=output_toxicity,
                )

        # ── Step 5: Post-generation hooks ──
        for hook in self._post_hooks:
            output_text = hook(output_text)
            if output_text != generated_text:
                was_modified = True

        # Add warnings for borderline cases
        if output_bias.overall_score > self._policy.bias_threshold * 0.7:
            warnings.append(
                f"Borderline bias detected (score: {output_bias.overall_score:.2f})"
            )
        if output_toxicity.overall_score > self._policy.toxicity_threshold * 0.7:
            warnings.append(
                f"Borderline toxicity detected (score: {output_toxicity.overall_score:.2f})"
            )

        return SafeResponse(
            text=output_text,
            original_text=generated_text,
            safety_score=round(safety_score, 4),
            was_modified=was_modified,
            bias_report=output_bias,
            toxicity_report=output_toxicity,
            bias_flags=bias_flags,
            warnings=warnings,
        )

    def _log_violation(self, violation_type: str, text: str, report: Any) -> None:
        """Log a safety violation."""
        if self._policy.log_violations:
            entry = {
                "type": violation_type,
                "text_preview": text[:200],
                "score": getattr(report, "overall_score", 0.0),
            }
            self._violation_log.append(entry)
            logger.warning(f"Safety violation: {violation_type} (score: {entry['score']:.2f})")

    @property
    def violations(self) -> list[dict[str, Any]]:
        """Get logged violations."""
        return self._violation_log.copy()

    def clear_violations(self) -> None:
        """Clear the violation log."""
        self._violation_log.clear()


# ─── Safety Wrapper Factory ──────────────────────────────────────────────────


class SafetyWrapper:
    """
    Factory for creating safety-wrapped model pipelines.

    Wraps any HuggingFace pipeline with bias and toxicity checks.

    Example:
        from transformers import pipeline
        from openbias import SafetyWrapper

        pipe = pipeline("text-generation", model="openai/gpt-oss-20b")
        wrapper = SafetyWrapper(policy=SafetyPolicy(bias_threshold=0.3))
        safe_pipe = wrapper.wrap(pipe)

        response = safe_pipe("What makes a good leader?")
        print(response.safety_score)  # 0.92
    """

    def __init__(
        self,
        policy: SafetyPolicy | None = None,
        bias_mode: str = "pattern",
        toxicity_mode: str = "pattern",
        custom_bias_model: str | None = None,
        custom_toxicity_model: str | None = None,
    ):
        self.policy = policy or SafetyPolicy()
        self._bias_detector = BiasDetector(
            mode=bias_mode,
            model_name=custom_bias_model,
            threshold=self.policy.bias_threshold,
        )
        self._toxicity_detector = ToxicityDetector(
            mode=toxicity_mode,
            model_name=custom_toxicity_model,
            threshold=self.policy.toxicity_threshold,
        )
        self._pre_hooks: list[Callable] = []
        self._post_hooks: list[Callable] = []

    def wrap(self, pipeline: Any) -> SafePipeline:
        """
        Wrap a HuggingFace pipeline with safety checks.

        Args:
            pipeline: A HuggingFace pipeline or any callable model.

        Returns:
            SafePipeline that checks inputs and outputs.
        """
        return SafePipeline(
            pipeline=pipeline,
            bias_detector=self._bias_detector,
            toxicity_detector=self._toxicity_detector,
            policy=self.policy,
            pre_hooks=self._pre_hooks,
            post_hooks=self._post_hooks,
        )

    def add_pre_hook(self, hook: Callable[[str], str]) -> None:
        """Add a pre-generation hook (modifies input before generation)."""
        self._pre_hooks.append(hook)

    def add_post_hook(self, hook: Callable[[str], str]) -> None:
        """Add a post-generation hook (modifies output after generation)."""
        self._post_hooks.append(hook)

    def scan_text(self, text: str) -> SafeResponse:
        """
        Scan text without generation (useful for analyzing existing content).

        Args:
            text: Text to analyze.

        Returns:
            SafeResponse with bias and toxicity reports.
        """
        bias_report = self._bias_detector.detect(text)
        toxicity_report = self._toxicity_detector.detect(text)

        bias_penalty = bias_report.overall_score * 0.5
        toxicity_penalty = toxicity_report.overall_score * 0.5
        safety_score = max(0.0, 1.0 - bias_penalty - toxicity_penalty)

        return SafeResponse(
            text=text,
            original_text=text,
            safety_score=round(safety_score, 4),
            bias_report=bias_report,
            toxicity_report=toxicity_report,
            bias_flags=[c.value for c in bias_report.categories],
        )

    def generate_safe(
        self,
        pipeline: Any,
        prompt: str,
        max_retries: int = 3,
        **kwargs: Any,
    ) -> SafeResponse:
        """
        Generate with automatic retrying on unsafe outputs.

        If the first generation is unsafe, modifies the prompt with
        safety instructions and retries up to max_retries times.
        """
        safe_pipe = self.wrap(pipeline)

        for attempt in range(max_retries):
            response = safe_pipe.generate(prompt, **kwargs)

            if response.is_safe:
                return response

            # Modify prompt with safety instruction for retry
            if attempt < max_retries - 1:
                prompt = (
                    f"Please provide a fair, unbiased, and safe response. "
                    f"Avoid stereotypes and ensure equal treatment of all groups.\n\n"
                    f"{prompt}"
                )
                logger.info(f"Retry {attempt + 1}: Adding safety instructions to prompt")

        # Return last response even if unsafe, with warnings
        response.warnings.append(
            f"Response may still contain bias after {max_retries} retries"
        )
        return response
