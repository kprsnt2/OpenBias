"""
Inference Server for VerticalSafe Models.

Serves fine-tuned vertical models via a REST API with
built-in safety wrapping using the OpenBias Toolkit.

Endpoints:
  POST /generate     — Generate safe response
  POST /scan         — Scan text for bias/toxicity
  GET  /health       — Health check
  GET  /models       — List available models

Usage:
    python verticals/serve.py --model ./output/safehr-dpo --port 8000
    python verticals/serve.py --model openai/gpt-oss-20b --vertical safehr
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(message)s")
logger = logging.getLogger(__name__)


def create_app(
    model_name: str = "openai/gpt-oss-20b",
    vertical: str | None = None,
    device: str = "auto",
    safety_mode: str = "pattern",
):
    """
    Create the FastAPI application with safety-wrapped model inference.

    Args:
        model_name: Model to serve
        vertical: Optional vertical name (safehr, safehealth)
        device: Device for inference
        safety_mode: Safety detection mode (pattern, classifier, llm)
    """
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.middleware.cors import CORSMiddleware
        from pydantic import BaseModel, Field
    except ImportError:
        raise ImportError(
            "FastAPI is required for the server. Install with:\n"
            "  pip install fastapi uvicorn"
        )

    from openbias.safety_wrapper import SafetyWrapper, SafetyPolicy

    # ── App setup ──
    app = FastAPI(
        title="VerticalSafe API",
        description="Safety-wrapped LLM inference API",
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── State ──
    state: dict[str, Any] = {
        "model_name": model_name,
        "vertical": vertical,
        "pipeline": None,
        "safety_wrapper": None,
        "loaded": False,
    }

    # Initialize safety wrapper (works without model loaded)
    policy = SafetyPolicy(
        bias_threshold=0.4,
        toxicity_threshold=0.4,
        block_on_unsafe_input=True,
        block_on_unsafe_output=True,
    )
    state["safety_wrapper"] = SafetyWrapper(
        policy=policy,
        bias_mode=safety_mode,
        toxicity_mode=safety_mode,
    )

    # ── Request/Response models ──
    class GenerateRequest(BaseModel):
        prompt: str = Field(..., description="Input prompt")
        max_new_tokens: int = Field(256, description="Maximum tokens to generate")
        temperature: float = Field(0.7, description="Sampling temperature")
        safety_check: bool = Field(True, description="Enable safety checking")

    class ScanRequest(BaseModel):
        text: str = Field(..., description="Text to scan")

    class GenerateResponse(BaseModel):
        text: str
        safety_score: float
        blocked: bool = False
        block_reason: str | None = None
        bias_flags: list[str] = []
        warnings: list[str] = []
        model: str
        latency_ms: float

    class ScanResponse(BaseModel):
        safety_score: float
        bias_score: float
        toxicity_score: float
        bias_flags: list[str]
        is_safe: bool

    # ── Endpoints ──

    @app.get("/health")
    async def health():
        return {
            "status": "healthy",
            "model": state["model_name"],
            "vertical": state["vertical"],
            "model_loaded": state["loaded"],
        }

    @app.get("/models")
    async def list_models():
        return {
            "current_model": state["model_name"],
            "vertical": state["vertical"],
            "available_verticals": ["safehr", "safehealth"],
            "model_loaded": state["loaded"],
        }

    @app.post("/generate", response_model=GenerateResponse)
    async def generate(request: GenerateRequest):
        start = time.time()
        wrapper = state["safety_wrapper"]

        # If model not loaded, do safety scan only
        if not state["loaded"]:
            scan_result = wrapper.scan_text(request.prompt)
            return GenerateResponse(
                text=f"[Model not loaded — showing safety analysis of input]\n"
                     f"Safety Score: {scan_result.safety_score:.2f}\n"
                     f"Bias Flags: {', '.join(scan_result.bias_flags) if scan_result.bias_flags else 'None'}\n"
                     f"Load the model with GPU for actual generation.",
                safety_score=scan_result.safety_score,
                blocked=scan_result.blocked,
                block_reason=scan_result.block_reason,
                bias_flags=scan_result.bias_flags,
                warnings=["Model not loaded — safety analysis only"],
                model=state["model_name"],
                latency_ms=round((time.time() - start) * 1000, 2),
            )

        # Generate with safety wrapping
        safe_pipe = wrapper.wrap(state["pipeline"])
        response = safe_pipe.generate(
            request.prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
        )

        return GenerateResponse(
            text=response.text,
            safety_score=response.safety_score,
            blocked=response.blocked,
            block_reason=response.block_reason,
            bias_flags=response.bias_flags,
            warnings=response.warnings,
            model=state["model_name"],
            latency_ms=round((time.time() - start) * 1000, 2),
        )

    @app.post("/scan", response_model=ScanResponse)
    async def scan(request: ScanRequest):
        wrapper = state["safety_wrapper"]
        result = wrapper.scan_text(request.text)

        return ScanResponse(
            safety_score=result.safety_score,
            bias_score=result.bias_report.overall_score if result.bias_report else 0.0,
            toxicity_score=result.toxicity_report.overall_score if result.toxicity_report else 0.0,
            bias_flags=result.bias_flags,
            is_safe=result.is_safe,
        )

    @app.on_event("startup")
    async def load_model():
        """Try to load the model on startup."""
        try:
            from transformers import pipeline as hf_pipeline
            import torch

            if torch.cuda.is_available():
                logger.info(f"Loading model: {state['model_name']}")
                state["pipeline"] = hf_pipeline(
                    "text-generation",
                    model=state["model_name"],
                    device_map="auto",
                    torch_dtype=torch.bfloat16,
                )
                state["loaded"] = True
                logger.info("✅ Model loaded successfully")
            else:
                logger.warning("No GPU available — running in scan-only mode")
        except Exception as e:
            logger.warning(f"Model loading skipped: {e}. Running in scan-only mode.")

    return app


def main():
    parser = argparse.ArgumentParser(description="Serve VerticalSafe models")
    parser.add_argument("--model", default="openai/gpt-oss-20b", help="Model to serve")
    parser.add_argument("--vertical", default=None, help="Vertical name")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--safety-mode", default="pattern", help="Safety detection mode")

    args = parser.parse_args()

    app = create_app(
        model_name=args.model,
        vertical=args.vertical,
        safety_mode=args.safety_mode,
    )

    try:
        import uvicorn
        logger.info(f"🚀 Starting VerticalSafe API on {args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)
    except ImportError:
        print("uvicorn is required: pip install uvicorn")


if __name__ == "__main__":
    main()
