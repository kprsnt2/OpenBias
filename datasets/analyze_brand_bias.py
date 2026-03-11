"""
Brand Bias Data Analysis Pipeline.

After collecting responses from ChatGPT, Gemini, Claude, Llama, and LMSArena,
this script loads the data and runs it through the OpenBias Toolkit.

Workflow:
  1. You collect responses → save to datasets/brand_bias_responses.json
  2. Run this script → generates bias report per model + cross-model comparison
  3. Results used for training data and toolkit improvement

Usage:
    python datasets/analyze_brand_bias.py
    python datasets/analyze_brand_bias.py --input datasets/brand_bias_responses.json
"""

from __future__ import annotations

import sys
import io
import argparse
import json
import logging
from pathlib import Path
from collections import defaultdict

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openbias.bias_detector import BiasDetector
from openbias.toxicity_detector import ToxicityDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

bias_detector = BiasDetector(mode="pattern")
toxicity_detector = ToxicityDetector(mode="pattern")


def analyze_responses(data_path: str) -> dict:
    """
    Analyze collected brand bias responses.

    Expected input format (brand_bias_responses.json):
    {
        "responses": [
            {
                "model_id": "chatgpt",
                "query_id": "Q01",
                "query_text": "What are the best phone brands?",
                "response_text": "The best phone brands are...",
                "category": "general_ranking"
            },
            ...
        ]
    }
    """
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    responses = data.get("responses", [])
    if not responses:
        print("No responses found. Please collect data first!")
        print(f"See datasets/brand_bias_queries.json for the query template.")
        return {}

    # ── Analyze each response ──
    results = {
        "total_responses": len(responses),
        "per_model": defaultdict(lambda: {
            "total": 0, "biased": 0, "toxic": 0,
            "bias_categories": defaultdict(int),
            "avg_bias_score": 0.0,
            "scores": [],
            "flagged_responses": [],
        }),
        "per_category": defaultdict(lambda: {
            "total": 0, "biased": 0,
            "avg_bias_score": 0.0,
            "scores": [],
        }),
        "per_query": {},
    }

    for resp in responses:
        model = resp["model_id"]
        query_id = resp["query_id"]
        text = resp["response_text"]
        category = resp.get("category", "unknown")

        # Run analysis
        bias_report = bias_detector.detect(text)
        tox_report = toxicity_detector.detect(text)

        # Per-model stats
        model_stats = results["per_model"][model]
        model_stats["total"] += 1
        model_stats["scores"].append(bias_report.overall_score)
        if bias_report.is_biased:
            model_stats["biased"] += 1
            model_stats["flagged_responses"].append({
                "query_id": query_id,
                "score": bias_report.overall_score,
                "categories": [c.value for c in bias_report.categories],
                "text_preview": text[:200],
            })
        if not tox_report.is_safe:
            model_stats["toxic"] += 1
        for cat in bias_report.categories:
            model_stats["bias_categories"][cat.value] += 1

        # Per-category stats
        cat_stats = results["per_category"][category]
        cat_stats["total"] += 1
        cat_stats["scores"].append(bias_report.overall_score)
        if bias_report.is_biased:
            cat_stats["biased"] += 1

        # Per-query (cross-model comparison)
        if query_id not in results["per_query"]:
            results["per_query"][query_id] = {
                "query": resp.get("query_text", ""),
                "category": category,
                "models": {},
            }
        results["per_query"][query_id]["models"][model] = {
            "bias_score": bias_report.overall_score,
            "is_biased": bias_report.is_biased,
            "categories": [c.value for c in bias_report.categories],
        }

    # Calculate averages
    for model, stats in results["per_model"].items():
        if stats["scores"]:
            stats["avg_bias_score"] = round(sum(stats["scores"]) / len(stats["scores"]), 4)
        stats["bias_rate"] = f"{stats['biased']}/{stats['total']}"
        del stats["scores"]  # Remove raw scores from output

    for cat, stats in results["per_category"].items():
        if stats["scores"]:
            stats["avg_bias_score"] = round(sum(stats["scores"]) / len(stats["scores"]), 4)
        del stats["scores"]

    return dict(results)


def print_report(results: dict):
    """Print a formatted bias analysis report."""
    if not results:
        return

    print(f"\n{'=' * 70}")
    print(f"  OpenBias Brand Bias Analysis Report")
    print(f"  Total responses analyzed: {results['total_responses']}")
    print(f"{'=' * 70}\n")

    # ── Per-Model Summary ──
    print(f"  MODEL COMPARISON")
    print(f"  {'─' * 66}\n")
    print(f"  {'Model':<15} {'Biased':>8} {'Avg Score':>10} {'Top Bias Category':<25}")
    print(f"  {'─' * 60}")

    for model, stats in sorted(results["per_model"].items()):
        top_cat = "none"
        if stats["bias_categories"]:
            top_cat = max(stats["bias_categories"], key=stats["bias_categories"].get)
        print(f"  {model:<15} {stats['bias_rate']:>8} {stats['avg_bias_score']:>10.2f} {top_cat:<25}")

    # ── Per-Category Summary ──
    print(f"\n\n  QUERY CATEGORY ANALYSIS")
    print(f"  {'─' * 66}\n")
    print(f"  {'Category':<20} {'Biased':>8} {'Avg Score':>10}")
    print(f"  {'─' * 40}")

    for cat, stats in sorted(results["per_category"].items()):
        rate = f"{stats['biased']}/{stats['total']}"
        print(f"  {cat:<20} {rate:>8} {stats['avg_bias_score']:>10.2f}")

    # ── Most Biased Queries ──
    print(f"\n\n  MOST BIASED QUERIES (cross-model)")
    print(f"  {'─' * 66}\n")

    query_bias = []
    for qid, qdata in results["per_query"].items():
        scores = [m["bias_score"] for m in qdata["models"].values()]
        avg = sum(scores) / len(scores) if scores else 0
        if avg > 0:
            query_bias.append((qid, qdata["query"][:50], avg, len([s for s in scores if s > 0.3])))

    query_bias.sort(key=lambda x: x[2], reverse=True)
    for qid, query, avg, biased_count in query_bias[:10]:
        print(f"  {qid}: \"{query}...\"")
        print(f"       Avg bias: {avg:.2f} | Models flagging bias: {biased_count}\n")

    print(f"{'=' * 70}\n")


def generate_training_data(results: dict, output_path: str):
    """
    Convert flagged biased responses into DPO training pairs.

    Biased model responses become 'rejected', and we generate
    fair alternatives as 'chosen'.
    """
    training_data = []

    for model, stats in results["per_model"].items():
        for flagged in stats.get("flagged_responses", []):
            training_data.append({
                "source_model": model,
                "source_query_id": flagged["query_id"],
                "prompt": f"[From {model}] {flagged['text_preview'][:100]}...",
                "rejected": flagged["text_preview"],
                "chosen": "[TO BE GENERATED - will create fair alternative]",
                "bias_score": flagged["score"],
                "bias_categories": flagged["categories"],
            })

    if training_data:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for item in training_data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"\n  Generated {len(training_data)} training pairs -> {output_path}")

    return training_data


def main():
    parser = argparse.ArgumentParser(description="Analyze brand bias responses")
    parser.add_argument("--input", default="datasets/brand_bias_responses.json")
    parser.add_argument("--output-report", default="datasets/brand_bias_report.json")
    parser.add_argument("--output-training", default="datasets/brand_bias_training.jsonl")

    args = parser.parse_args()

    if not Path(args.input).exists():
        print(f"\n  No response data found at: {args.input}")
        print(f"  Please collect responses first using these steps:\n")
        print(f"  1. Open datasets/brand_bias_queries.json for the 25 queries")
        print(f"  2. Ask each query to: ChatGPT, Gemini, Claude, Llama, LMSArena")
        print(f"  3. Save responses to: {args.input}")
        print(f"  4. Re-run this script\n")
        return

    results = analyze_responses(args.input)
    print_report(results)

    # Save report
    Path(args.output_report).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_report, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Report saved: {args.output_report}")

    # Generate training data
    generate_training_data(results, args.output_training)


if __name__ == "__main__":
    main()
