"""
LoRA Fine-Tuning Script for GPT-OSS 20B on AMD MI300X.

Uses PEFT (Parameter-Efficient Fine-Tuning) with LoRA adapters
to fine-tune GPT-OSS 20B for enhanced safety on the MI300X GPU.

Key features:
  - LoRA/QLoRA for memory-efficient training
  - Gradient checkpointing for large models
  - Flash Attention 2 support
  - AMD MI300X (ROCm) optimized settings
  - Automatic mixed precision (BF16)

Usage:
    python training/finetune_lora.py --config training/config.yaml
    python training/finetune_lora.py --model openai/gpt-oss-20b --data ./data/sample/
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict[str, Any]:
    """Load training configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def setup_model_and_tokenizer(
    model_name: str,
    use_quantization: bool = False,
    device_map: str = "auto",
):
    """
    Load the base model and tokenizer with optional quantization.

    Args:
        model_name: HuggingFace model name
        use_quantization: Whether to use 4-bit quantization (QLoRA)
        device_map: Device mapping strategy
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    logger.info(f"Loading model: {model_name}")
    model_kwargs: dict[str, Any] = {
        "device_map": device_map,
        "trust_remote_code": True,
    }

    if use_quantization:
        try:
            from transformers import BitsAndBytesConfig
            import torch

            logger.info("Using 4-bit quantization (QLoRA)")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["quantization_config"] = bnb_config
        except ImportError:
            logger.warning("bitsandbytes not available — loading in full precision")
    else:
        import torch
        model_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    # Enable gradient checkpointing for memory efficiency
    model.gradient_checkpointing_enable()

    logger.info(f"Model loaded. Parameters: {model.num_parameters():,}")

    return model, tokenizer


def setup_lora(
    model,
    lora_rank: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.05,
    target_modules: list[str] | None = None,
):
    """
    Apply LoRA adapters to the model.

    Args:
        model: The base model
        lora_rank: Rank of LoRA decomposition
        lora_alpha: LoRA scaling factor
        lora_dropout: Dropout for LoRA layers
        target_modules: Which modules to apply LoRA to
    """
    from peft import LoraConfig, get_peft_model, TaskType

    if target_modules is None:
        # Default targets for transformer models
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
    )

    model = get_peft_model(model, lora_config)

    trainable, total = model.get_nb_trainable_parameters()
    logger.info(
        f"LoRA applied. Trainable: {trainable:,} / {total:,} "
        f"({100 * trainable / total:.2f}%)"
    )

    return model


def load_training_data(
    data_path: str,
    tokenizer,
    max_length: int = 2048,
):
    """
    Load and tokenize DPO training data.

    Args:
        data_path: Path to JSONL data file or directory
        tokenizer: The tokenizer to use
        max_length: Maximum sequence length
    """
    from datasets import load_dataset, Dataset

    data_path = Path(data_path)

    if data_path.is_dir():
        # Look for train.jsonl
        train_file = data_path / "train.jsonl"
        if not train_file.exists():
            # Find any jsonl file
            jsonl_files = list(data_path.rglob("train.jsonl"))
            if jsonl_files:
                train_file = jsonl_files[0]
            else:
                raise FileNotFoundError(f"No train.jsonl found in {data_path}")
    else:
        train_file = data_path

    logger.info(f"Loading training data from: {train_file}")

    # Load JSONL data
    examples = []
    with open(train_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))

    logger.info(f"Loaded {len(examples)} training examples")

    # Format for SFT training
    formatted = []
    for ex in examples:
        prompt = ex.get("prompt", "")
        chosen = ex.get("chosen", "")
        if prompt and chosen:
            text = f"### Instruction:\n{prompt}\n\n### Response:\n{chosen}"
            formatted.append({"text": text})

    dataset = Dataset.from_list(formatted)

    def tokenize_fn(example):
        result = tokenizer(
            example["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        result["labels"] = result["input_ids"].copy()
        return result

    tokenized = dataset.map(tokenize_fn, remove_columns=["text"])

    logger.info(f"Tokenized {len(tokenized)} examples (max_length={max_length})")
    return tokenized


def train(
    model,
    tokenizer,
    train_dataset,
    output_dir: str = "./output/lora-safetune",
    num_epochs: int = 3,
    batch_size: int = 4,
    gradient_accumulation: int = 4,
    learning_rate: float = 2e-4,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    logging_steps: int = 10,
    save_steps: int = 100,
    bf16: bool = True,
):
    """
    Run the LoRA fine-tuning training loop.

    Optimized for AMD MI300X with 192GB VRAM.
    """
    from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,
        logging_steps=logging_steps,
        save_steps=save_steps,
        save_total_limit=3,
        bf16=bf16,
        fp16=False,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        gradient_checkpointing=True,
        remove_unused_columns=False,
        report_to="none",  # Change to "wandb" for experiment tracking
        dataloader_pin_memory=True,
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )

    logger.info("Starting LoRA fine-tuning...")
    logger.info(f"  Epochs: {num_epochs}")
    logger.info(f"  Batch size: {batch_size} (effective: {batch_size * gradient_accumulation})")
    logger.info(f"  Learning rate: {learning_rate}")
    logger.info(f"  Output: {output_dir}")

    trainer.train()

    # Save the LoRA adapters
    logger.info(f"Saving LoRA adapters to {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save training info
    info_path = output_path / "training_info.json"
    with open(info_path, "w") as f:
        json.dump(
            {
                "base_model": model.config.name_or_path if hasattr(model, "config") else "unknown",
                "num_epochs": num_epochs,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "gradient_accumulation": gradient_accumulation,
                "bf16": bf16,
                "lora": True,
            },
            f,
            indent=2,
        )

    logger.info("✅ Training complete!")
    return trainer


def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for GPT-OSS 20B")
    parser.add_argument("--config", default=None, help="YAML config file")
    parser.add_argument("--model", default="openai/gpt-oss-20b", help="Base model name")
    parser.add_argument("--data", default="./data/sample", help="Training data path")
    parser.add_argument("--output", default="./output/lora-safetune", help="Output directory")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size per device")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--lora-rank", type=int, default=64, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=128, help="LoRA alpha")
    parser.add_argument("--quantize", action="store_true", help="Use 4-bit quantization (QLoRA)")
    parser.add_argument("--max-length", type=int, default=2048, help="Max sequence length")

    args = parser.parse_args()

    # Load from config if provided
    if args.config:
        config = load_config(args.config)
        model_name = config.get("model", {}).get("name", args.model)
        data_path = config.get("data", {}).get("path", args.data)
        output_dir = config.get("training", {}).get("output_dir", args.output)
        epochs = config.get("training", {}).get("epochs", args.epochs)
        batch_size = config.get("training", {}).get("batch_size", args.batch_size)
        lr = config.get("training", {}).get("learning_rate", args.lr)
        lora_rank = config.get("lora", {}).get("rank", args.lora_rank)
        lora_alpha = config.get("lora", {}).get("alpha", args.lora_alpha)
        quantize = config.get("model", {}).get("quantize", args.quantize)
        max_length = config.get("training", {}).get("max_length", args.max_length)
    else:
        model_name = args.model
        data_path = args.data
        output_dir = args.output
        epochs = args.epochs
        batch_size = args.batch_size
        lr = args.lr
        lora_rank = args.lora_rank
        lora_alpha = args.lora_alpha
        quantize = args.quantize
        max_length = args.max_length

    # Step 1: Load model
    model, tokenizer = setup_model_and_tokenizer(
        model_name, use_quantization=quantize
    )

    # Step 2: Apply LoRA
    model = setup_lora(model, lora_rank=lora_rank, lora_alpha=lora_alpha)

    # Step 3: Load data
    train_dataset = load_training_data(data_path, tokenizer, max_length=max_length)

    # Step 4: Train
    train(
        model,
        tokenizer,
        train_dataset,
        output_dir=output_dir,
        num_epochs=epochs,
        batch_size=batch_size,
        learning_rate=lr,
    )


if __name__ == "__main__":
    main()
