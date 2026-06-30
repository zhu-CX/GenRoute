import argparse
import json
import os
import numpy as np
from tqdm import tqdm


def calculate_soft_labels(metrics, layers, alpha=0.5, temperature=1.0):
    utilities = []

    deepest_layer = str(max(layers))
    e_max = metrics.get(deepest_layer, {}).get("energy_joules", 1.0)
    if e_max <= 0:
        e_max = 1.0

    for layer in layers:
        layer_metrics = metrics.get(str(layer), {})
        is_correct = layer_metrics.get("is_correct", False)
        conf = layer_metrics.get("confidence", 0.0001)
        energy = layer_metrics.get("energy_joules", 0.0)

        cost_penalty = alpha * (energy / e_max)

        if is_correct:
            u = conf - cost_penalty
        else:
            u = -1.0 - cost_penalty

        utilities.append(u)

    utilities = np.array(utilities)

    scaled_u = utilities / temperature
    scaled_u -= np.max(scaled_u)
    exp_u = np.exp(scaled_u)
    soft_labels = exp_u / np.sum(exp_u)

    sample_weight = np.std(utilities)

    return [round(float(p), 4) for p in soft_labels], round(float(sample_weight), 4), [round(float(u), 4) for u in utilities]


def main():
    parser = argparse.ArgumentParser(description="Generate SW-Ranking Soft Labels for Dynamic Routing")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the merged JSON dataset")
    parser.add_argument("--output_file", type=str, required=True, help="Path to save the generated soft labels dataset")
    parser.add_argument("--layers", type=int, nargs='+', default=[14, 20, 26, 32], help="List of exit layers")
    parser.add_argument("--alpha", type=float, default=0.5, help="Energy cost penalty coefficient")
    parser.add_argument("--temperature", type=float, default=1.0, help="Softmax temperature")
    args = parser.parse_args()

    print(f"Loading dataset: {args.input_file}")
    if not os.path.exists(args.input_file):
        print(f"Error: Input file not found!")
        return

    with open(args.input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = data.get("samples", [])
    if not samples:
        print("Error: Dataset is empty!")
        return

    print(f"Generating soft labels | layers: {args.layers} | alpha={args.alpha} | temperature={args.temperature}")

    max_weight = 0.0

    for sample in tqdm(samples):
        metrics = sample.get("metrics", {})

        soft_labels, weight, utilities = calculate_soft_labels(
            metrics, args.layers, alpha=args.alpha, temperature=args.temperature
        )

        sample["training_signals"] = {
            "layers": args.layers,
            "utilities": utilities,
            "soft_labels": soft_labels,
            "raw_weight": weight
        }

        if weight > max_weight:
            max_weight = weight

    print("\nNormalizing sample weights...")
    for sample in samples:
        normalized_weight = sample["training_signals"]["raw_weight"] / max_weight if max_weight > 0 else 1.0
        sample["training_signals"]["normalized_weight"] = round(normalized_weight, 4)

    data["samples"] = samples
    data["hyperparameters"] = {
        "alpha": args.alpha,
        "temperature": args.temperature,
        "layers": args.layers,
        "weight_strategy": "Normalized Standard Deviation of Utilities"
    }

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)

    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

    print(f"\nSoft labels dataset saved to:\n   {args.output_file}")


if __name__ == "__main__":
    main()
