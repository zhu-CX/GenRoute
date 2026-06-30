import argparse
import json
import os
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description="Sweep thresholds to find the optimal dynamic routing strategy")
    parser.add_argument("--search_dataset", type=str, required=True, help="Path to the threshold search dataset")
    parser.add_argument("--router_model_dir", type=str, required=True, help="Path to the trained Router model")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save sweep results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading Router model: {args.router_model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.router_model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.router_model_dir)
    model.to(device)
    model.eval()

    print(f"Loading threshold search dataset: {args.search_dataset}")
    with open(args.search_dataset, 'r', encoding='utf-8') as f:
        samples = json.load(f).get("samples", [])

    print("Running Router predictions on search dataset...")
    router_predictions = []
    with torch.no_grad():
        for sample in tqdm(samples):
            inst = sample.get("instruction", "").strip()
            inp = sample.get("input", "").strip()
            text = f"Question: {inp} | Task: {inst}" if inst else inp

            inputs = tokenizer(text, max_length=256, padding="max_length", truncation=True, return_tensors="pt").to(device)
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()

            router_predictions.append({"probs": probs, "metrics": sample.get("metrics", {})})

    baseline_correct = sum([1 for p in router_predictions if p["metrics"].get("32", {}).get("is_correct", False)])
    baseline_acc = baseline_correct / len(samples) * 100
    baseline_energy = sum([p["metrics"].get("32", {}).get("energy_joules", 1.0) for p in router_predictions])

    thresholds = [round(t * 0.01, 2) for t in range(101)]
    results = []

    print(f"\n{'Threshold':<10} | {'Accuracy':<10} | {'Energy Savings':<15} | {'Exit Distribution (14/20/26/32)'}")
    print("-" * 75)

    for t in thresholds:
        correct_count = 0
        total_energy = 0.0
        exit_counts = {14: 0, 20: 0, 26: 0, 32: 0}

        for pred in router_predictions:
            probs = pred["probs"]
            metrics = pred["metrics"]

            exit_layer = 32
            for idx, layer in enumerate([14, 20, 26]):
                if probs[idx] >= t:
                    exit_layer = layer
                    break

            exit_counts[exit_layer] += 1
            if metrics.get(str(exit_layer), {}).get("is_correct", False):
                correct_count += 1

            e = metrics.get(str(exit_layer), {}).get("energy_joules", 0.0)
            if e <= 0:
                e = exit_layer / 32.0
            total_energy += e

        acc = correct_count / len(samples) * 100
        energy_savings = (baseline_energy - total_energy) / baseline_energy * 100 if baseline_energy > 0 else 0.0

        results.append({
            "threshold": round(t, 2), "accuracy": round(acc, 2), "energy_savings": round(energy_savings, 2)
        })

        dist_str = f"{exit_counts[14]:>4}/{exit_counts[20]:>4}/{exit_counts[26]:>4}/{exit_counts[32]:>4}"
        print(f"{t:<10.2f} | {acc:<9.2f}% | {energy_savings:>6.2f}%         | {dist_str}")

    print("-" * 75)
    print(f"Baseline (all layers 32) accuracy: {baseline_acc:.2f}%, energy savings: 0.00%")

    os.makedirs(args.output_dir, exist_ok=True)
    save_path = os.path.join(args.output_dir, "threshold_sweep_results.json")
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()
