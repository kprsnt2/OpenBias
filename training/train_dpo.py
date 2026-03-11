"""
DPO (Direct Preference Optimization) Alignment Training Script.

Aligns GPT-OSS 20B to prefer safe, unbiased outputs using DPO,
which is simpler and more stable than RLHF while achieving similar results.

DPO directly optimizes the model to increase the probability of preferred
(safe) responses and decrease probability of rejected (biased/unsafe) ones.

Usage:
    python training/train_dpo.py --config training/config.yaml
    python training/train_dpo.py --model openai/gpt-oss-20b --data ./data/sample/
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict[str, Any]:
    """Load training configuration."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_dpo_data(data_path: str, max_samples: int | None = None):
    """
    Load DPO preference pairs from JSONL.

    Expected format per line:
    {"prompt": "...", "chosen": "...", "rejected": "..."}
    """
    from datasets import Dataset

    data_path = Path(data_path)
    if data_path.is_dir():
        train_file = data_path / "train.jsonl"
        if not train_file.exists():
            files = list(data_path.rglob("train.jsonl"))
            train_file = files[0] if files else None
        if not train_file:
            raise FileNotFoundError(f"No train.jsonl in {data_path}")
    else:
        train_file = data_path

    logger.info(f"Loading DPO data from: {train_file}")

    examples = []
    with open(train_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ex = json.loads(line)
                if all(k in ex for k in ["prompt", "chosen", "rejected"]):
                    examples.append(ex)

    if max_samples:
        examples = examples[:max_samples]

    logger.info(f"Loaded {len(examples)} DPO preference pairs")
    return Dataset.from_list(examples)


def run_dpo_training(
    model_name: str = "openai/gpt-oss-20b",
    data_path: str = "./data/sample",
    output_dir: str = "./output/dpo-safetune",
    lora_rank: int = 64,
    lora_alpha: int = 128,
    num_epochs: int = 1,
    batch_size: int = 2,
    learning_rate: float = 5e-5,
    beta: float = 0.1,
    max_length: int = 1024,
    max_prompt_length: int = 512,
    use_quantization: bool = False,
    max_samples: int | None = None,
):
    """
    Run DPO alignment training.

    DPO Parameters:
      - beta: Controls how strongly the model diverges from the reference.
        Lower = stronger alignment, Higher = more conservative. Default 0.1.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, TaskType
    from trl import DPOTrainer, DPOConfig

    # ── Load tokenizer ──
    logger.info(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # ── Load model ──
    logger.info(f"Loading model: {model_name}")
    model_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16,
    }

    if use_quantization:
        try:
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["quantization_config"] = bnb_config
            logger.info("Using 4-bit quantization for QLoRA-DPO")
        except ImportError:
            logger.warning("bitsandbytes not available")

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    # ── LoRA config ──
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
    )

    # ── Load data ──
    train_dataset = load_dpo_data(data_path, max_samples=max_samples)

    # ── DPO Training config ──
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    dpo_config = DPOConfig(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        beta=beta,
        max_length=max_length,
        max_prompt_length=max_prompt_length,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        logging_steps=5,
        save_steps=50,
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="none",
    )

    # ── Initialize trainer ──
    logger.info("Initializing DPO trainer...")
    logger.info(f"  Beta: {beta}")
    logger.info(f"  Epochs: {num_epochs}")
    logger.info(f"  Batch size: {batch_size} (effective: {batch_size * 4})")
    logger.info(f"  Learning rate: {learning_rate}")
    logger.info(f"  Max length: {max_length}")

    trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    # ── Train ──
    logger.info("🚀 Starting DPO alignment training...")
    trainer.train()

    # ── Save ──
    logger.info(f"Saving DPO-aligned model to {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save training metadata
    info_path = output_path / "dpo_training_info.json"
    with open(info_path, "w") as f:
        json.dump(
            {
                "base_model": model_name,
                "method": "DPO",
                "beta": beta,
                "num_epochs": num_epochs,
                "learning_rate": learning_rate,
                "lora_rank": lora_rank,
                "lora_alpha": lora_alpha,
                "max_length": max_length,
                "training_samples": len(train_dataset),
            },
            f,
            indent=2,
        )

    logger.info("✅ DPO alignment training complete!")
    return trainer


def main():
    parser = argparse.ArgumentParser(description="DPO alignment training for safety")
    parser.add_argument("--config", default=None, help="YAML config file")
    parser.add_argument("--model", default="openai/gpt-oss-20b", help="Base model name")
    parser.add_argument("--data", default="./data/sample", help="DPO training data path")
    parser.add_argument("--output", default="./output/dpo-safetune", help="Output directory")
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size per device")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--beta", type=float, default=0.1, help="DPO beta parameter")
    parser.add_argument("--lora-rank", type=int, default=64, help="LoRA rank")
    parser.add_argument("--quantize", action="store_true", help="Use 4-bit quantization")
    parser.add_argument("--max-samples", type=int, default=None, help="Max training samples")

    args = parser.parse_args()

    if args.config:
        config = load_config(args.config)
        run_dpo_training(
            model_name=config.get("model", {}).get("name", args.model),
            data_path=config.get("data", {}).get("path", args.data),
            output_dir=config.get("dpo", {}).get("output_dir", args.output),
            lora_rank=config.get("lora", {}).get("rank", args.lora_rank),
            lora_alpha=config.get("lora", {}).get("alpha", 128),
            num_epochs=config.get("dpo", {}).get("epochs", args.epochs),
            batch_size=config.get("dpo", {}).get("batch_size", args.batch_size),
            learning_rate=config.get("dpo", {}).get("learning_rate", args.lr),
            beta=config.get("dpo", {}).get("beta", args.beta),
            use_quantization=config.get("model", {}).get("quantize", False),
        )
    else:
        run_dpo_training(
            model_name=args.model,
            data_path=args.data,
            output_dir=args.output,
            lora_rank=args.lora_rank,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            beta=args.beta,
            use_quantization=args.quantize,
            max_samples=args.max_samples,
        )


if __name__ == "__main__":
    main()
