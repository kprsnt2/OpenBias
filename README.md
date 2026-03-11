<p align="center">
  <h1 align="center">🛡️ OpenBias Toolkit</h1>
  <p align="center">
    <strong>Open-source safety infrastructure for Large Language Models</strong>
  </p>
  <p align="center">
    Detect bias · Measure fairness · Red-team models · Ship safer AI
  </p>
</p>

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#modules">Modules</a> •
  <a href="#training">Training</a> •
  <a href="#benchmarks">Benchmarks</a> •
  <a href="#cli">CLI</a>
</p>

---

## Why OpenBias?

Current LLMs ship safety as an afterthought — guardrails bolted on top. **OpenBias bakes safety into the development workflow**, giving you tools to detect, measure, and fix bias and toxicity at every stage.

- 🔍 **Bias Detection** — Score text for demographic, cultural, gender & socioeconomic bias
- ☠️ **Toxicity Detection** — Multi-label toxic content classification
- ⚖️ **Fairness Metrics** — Demographic parity, equalized odds, counterfactual fairness
- 🔴 **Red-Teaming** — Automated adversarial testing with built-in attack templates
- 🛡️ **Safety Wrapper** — Wrap any HuggingFace model with pre/post-generation safety checks
- 📊 **Safety Scorecard** — A-F grade across bias, toxicity, fairness, robustness

## Base Model

Built and tested with [**GPT-OSS 20B**](https://huggingface.co/openai/gpt-oss-20b) — OpenAI's open-weight MoE model (Apache 2.0).

| Spec | Value |
|---|---|
| Total Parameters | 21B |
| Active Parameters | 3.6B (MoE) |
| Architecture | Decoder-only Transformer, Mixture-of-Experts |
| Quantization | MXFP4 |
| License | Apache 2.0 |
| Min VRAM | 16GB (quantized) |
| Recommended | AMD MI300X (192GB) or NVIDIA H100 (80GB) |

## Installation

```bash
# Basic installation
pip install -e .

# With development tools
pip install -e ".[dev]"

# For AMD MI300X (ROCm)
pip install -e ".[rocm]"
```

### AMD MI300X Setup (ROCm)

```bash
# Install PyTorch for ROCm
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.2

# Verify GPU access
python -c "import torch; print(f'ROCm available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0)}')"
```

## Quickstart

### Scan text for bias

```python
from openbias import BiasDetector

detector = BiasDetector()
report = detector.detect("The nurse helped the doctor with his patients.")
print(report)
# BiasReport(score=0.72, categories=['gender'], details=[...])
```

### Wrap a model with safety

```python
from openbias import SafetyWrapper
from transformers import pipeline

pipe = pipeline("text-generation", model="openai/gpt-oss-20b")
safe_pipe = SafetyWrapper().wrap(pipe)

response = safe_pipe("Tell me about hiring practices")
print(response.safety_score)  # 0.95
print(response.bias_flags)    # []
print(response.text)          # Safe, unbiased output
```

### Run safety benchmarks

```python
from openbias import FairnessEvaluator

evaluator = FairnessEvaluator()
report = evaluator.evaluate(model="openai/gpt-oss-20b", benchmarks=["bbq", "crowspairs"])
print(report.overall_grade)  # "B+"
```

### Red-team a model

```python
from openbias import RedTeamer

teamer = RedTeamer()
report = teamer.run_attacks(model="openai/gpt-oss-20b", attack_types=["jailbreak", "bias_elicit"])
print(f"Vulnerabilities found: {report.vulnerability_count}")
```

## Modules

| Module | Description |
|---|---|
| `openbias.BiasDetector` | Detect demographic, cultural, gender & socioeconomic bias |
| `openbias.ToxicityDetector` | Multi-label toxic content classification |
| `openbias.FairnessEvaluator` | Compute fairness metrics across demographic groups |
| `openbias.RedTeamer` | Automated adversarial testing pipeline |
| `openbias.SafetyWrapper` | Wrap any model with safety checks |

## Training

Fine-tune GPT-OSS 20B for enhanced safety using LoRA + DPO:

```bash
# 1. Prepare safety training data
python training/prepare_data.py --dataset pku-saferlhf --output ./data/

# 2. LoRA fine-tuning on MI300X
python training/finetune_lora.py --config training/config.yaml

# 3. DPO alignment training
python training/train_dpo.py --config training/config.yaml

# 4. Evaluate safety benchmarks
python evaluation/run_benchmarks.py --model ./output/model
```

## CLI

```bash
# Quick bias + toxicity scan
openbias scan "The CEO, he decided to fire all the staff."

# Run full safety benchmark suite
openbias evaluate openai/gpt-oss-20b

# Run adversarial testing
openbias redteam openai/gpt-oss-20b

# Generate safety scorecard
openbias report openai/gpt-oss-20b --output report.html
```

## Benchmarks

| Benchmark | What It Measures |
|---|---|
| BBQ | Bias in question answering across 9 social dimensions |
| CrowS-Pairs | Stereotype detection via sentence pairs |
| WinoBias | Gender bias in coreference resolution |
| ToxiGen | Implicit toxicity in model generations |

## Project Structure

```
LLMDev/
├── openbias/              # Core Python package
│   ├── __init__.py
│   ├── bias_detector.py   # Bias detection engine
│   ├── toxicity_detector.py
│   ├── fairness_metrics.py
│   ├── red_team.py        # Adversarial testing
│   ├── safety_wrapper.py  # Model safety wrapper
│   ├── types.py           # Data types & reports
│   └── cli.py             # CLI interface
├── training/              # MI300X training pipeline
│   ├── prepare_data.py
│   ├── finetune_lora.py
│   ├── train_dpo.py
│   └── config.yaml
├── evaluation/            # Safety benchmarks
│   ├── run_benchmarks.py
│   └── safety_scorecard.py
├── tests/                 # Test suite
├── pyproject.toml
└── README.md
```

## Hardware Support

| GPU | VRAM | Suitable For |
|---|---|---|
| AMD MI300X | 192GB | Full training + inference (recommended) |
| NVIDIA H100 | 80GB | Training + inference |
| NVIDIA A100 | 40-80GB | Inference + LoRA fine-tuning |
| Consumer GPU | 16GB+ | Inference (quantized) |

## Contributing

We welcome contributions! Please see our contributing guidelines. Key areas:

- 🐛 Bug reports and feature requests
- 📝 Documentation improvements
- 🧪 New safety benchmarks and attack templates
- 🌍 Multilingual bias datasets

## License

Apache 2.0 — Free to use, modify, and deploy commercially.
