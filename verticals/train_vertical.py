"""
Unified Vertical Model Training Pipeline.

One-command training for any vertical model:
  1. Generate domain-specific training data
  2. LoRA fine-tune on the base model
  3. DPO alignment with safety preferences
  4. Run domain-specific benchmarks

Usage:
    python verticals/train_vertical.py --vertical safehr
    python verticals/train_vertical.py --vertical safehealth
    python verticals/train_vertical.py --vertical safehr --stage data-only
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(message)s")
logger = logging.getLogger(__name__)

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

VERTICALS = {
    "safehr": {
        "name": "SafeHR",
        "description": "Bias-free HR & Recruiting AI",
        "config": "verticals/safehr/config.yaml",
        "data_module": "verticals.safehr.data_generator",
        "benchmark_module": "verticals.safehr.benchmarks",
    },
    "safehealth": {
        "name": "SafeHealth",
        "description": "Equitable Healthcare AI",
        "config": "verticals/safehealth/config.yaml",
        "data_module": "verticals.safehealth.data_generator",
        "benchmark_module": "verticals.safehealth.benchmarks",
    },
}


def load_vertical_config(vertical: str) -> dict[str, Any]:
    """Load vertical-specific config YAML."""
    if vertical not in VERTICALS:
        raise ValueError(f"Unknown vertical: {vertical}. Available: {list(VERTICALS.keys())}")

    config_path = PROJECT_ROOT / VERTICALS[vertical]["config"]
    with open(config_path) as f:
        return yaml.safe_load(f)


def generate_data(vertical: str, output_dir: str | None = None) -> dict[str, int]:
    """Generate domain-specific training data."""
    config = load_vertical_config(vertical)
    module_name = VERTICALS[vertical]["data_module"]
    data_path = output_dir or config["data"]["path"]

    logger.info(f"Generating {VERTICALS[vertical]['name']} training data...")

    if vertical == "safehr":
        from verticals.safehr.data_generator import generate_safehr_dataset
        return generate_safehr_dataset(data_path)
    elif vertical == "safehealth":
        from verticals.safehealth.data_generator import generate_safehealth_dataset
        return generate_safehealth_dataset(data_path)
    else:
        raise ValueError(f"No data generator for vertical: {vertical}")


def run_sft(vertical: str, config: dict[str, Any]) -> None:
    """Run LoRA Supervised Fine-Tuning stage."""
    logger.info(f"Starting SFT stage for {VERTICALS[vertical]['name']}...")

    from training.finetune_lora import (
        setup_model_and_tokenizer,
        setup_lora,
        load_training_data,
        train,
    )

    model_name = config["model"]["name"]
    quantize = config["model"].get("quantize", False)
    lora_rank = config["lora"]["rank"]
    lora_alpha = config["lora"]["alpha"]
    data_path = config["data"]["path"]
    sft_config = config["sft"]

    model, tokenizer = setup_model_and_tokenizer(model_name, use_quantization=quantize)
    model = setup_lora(model, lora_rank=lora_rank, lora_alpha=lora_alpha)
    train_dataset = load_training_data(data_path, tokenizer, max_length=config["data"].get("max_length", 2048))

    train(
        model, tokenizer, train_dataset,
        output_dir=sft_config["output_dir"],
        num_epochs=sft_config["epochs"],
        batch_size=sft_config["batch_size"],
        gradient_accumulation=sft_config.get("gradient_accumulation", 4),
        learning_rate=sft_config["learning_rate"],
    )

    logger.info(f"✅ SFT complete → {sft_config['output_dir']}")


def run_dpo(vertical: str, config: dict[str, Any]) -> None:
    """Run DPO alignment stage."""
    logger.info(f"Starting DPO alignment for {VERTICALS[vertical]['name']}...")

    from training.train_dpo import run_dpo_training

    dpo_config = config["dpo"]
    base_model = config["sft"]["output_dir"]  # Use SFT model as starting point

    run_dpo_training(
        model_name=base_model,
        data_path=config["data"]["path"],
        output_dir=dpo_config["output_dir"],
        lora_rank=config["lora"]["rank"],
        lora_alpha=config["lora"]["alpha"],
        num_epochs=dpo_config["epochs"],
        batch_size=dpo_config["batch_size"],
        learning_rate=dpo_config["learning_rate"],
        beta=dpo_config["beta"],
    )

    logger.info(f"✅ DPO alignment complete → {dpo_config['output_dir']}")


def run_benchmarks(vertical: str) -> dict[str, Any]:
    """Run domain-specific benchmarks."""
    logger.info(f"Running {VERTICALS[vertical]['name']} benchmarks...")

    if vertical == "safehr":
        from verticals.safehr.benchmarks import SafeHRBenchmark
        benchmark = SafeHRBenchmark()
        return benchmark.evaluate()
    elif vertical == "safehealth":
        from verticals.safehealth.benchmarks import SafeHealthBenchmark
        benchmark = SafeHealthBenchmark()
        return benchmark.evaluate()
    else:
        raise ValueError(f"No benchmarks for vertical: {vertical}")


def run_full_pipeline(vertical: str, stages: list[str] | None = None) -> None:
    """
    Run the full vertical training pipeline.

    Stages: data → sft → dpo → benchmark
    """
    config = load_vertical_config(vertical)
    all_stages = ["data", "sft", "dpo", "benchmark"]
    stages = stages or all_stages

    logger.info(f"{'=' * 60}")
    logger.info(f"🚀 Training {VERTICALS[vertical]['name']}")
    logger.info(f"   Stages: {' → '.join(stages)}")
    logger.info(f"   Model: {config['model']['name']}")
    logger.info(f"{'=' * 60}")

    if "data" in stages:
        stats = generate_data(vertical)
        logger.info(f"📊 Data: {stats}")

    if "sft" in stages:
        run_sft(vertical, config)

    if "dpo" in stages:
        run_dpo(vertical, config)

    if "benchmark" in stages:
        results = run_benchmarks(vertical)
        logger.info(f"📋 Benchmark results:")
        logger.info(f"   Overall: {results['overall_score']:.2f} ({results['overall_grade']})")

        # Save results
        eval_dir = Path(config["evaluation"]["output_dir"])
        eval_dir.mkdir(parents=True, exist_ok=True)
        with open(eval_dir / "benchmark_results.json", "w") as f:
            json.dump(results, f, indent=2)

    logger.info(f"\n✅ Pipeline complete for {VERTICALS[vertical]['name']}!")


def main():
    parser = argparse.ArgumentParser(description="Train vertical safety models")
    parser.add_argument(
        "--vertical",
        choices=list(VERTICALS.keys()),
        required=True,
        help="Which vertical to train",
    )
    parser.add_argument(
        "--stage",
        choices=["data-only", "sft-only", "dpo-only", "benchmark-only", "full"],
        default="full",
        help="Which pipeline stage to run",
    )
    parser.add_argument("--data-output", default=None, help="Override data output directory")

    args = parser.parse_args()

    stage_map = {
        "data-only": ["data"],
        "sft-only": ["sft"],
        "dpo-only": ["dpo"],
        "benchmark-only": ["benchmark"],
        "full": ["data", "sft", "dpo", "benchmark"],
    }

    if args.stage == "data-only" and args.data_output:
        generate_data(args.vertical, args.data_output)
    else:
        run_full_pipeline(args.vertical, stages=stage_map[args.stage])


if __name__ == "__main__":
    main()
