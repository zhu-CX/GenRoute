import argparse
import json
import os
import random


def main():
    parser = argparse.ArgumentParser(description="Split evaluation dataset for threshold search and blind test")
    parser.add_argument("--input_file", type=str, required=True, help="Path to merged validation dataset")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--search_ratio", type=float, default=0.3, help="Ratio for threshold search set")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)

    print(f"Loading: {args.input_file}")
    with open(args.input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = data.get("samples", [])
    print(f"Total samples: {len(samples)}")

    random.shuffle(samples)

    split_idx = int(len(samples) * args.search_ratio)
    search_samples = samples[:split_idx]
    test_samples = samples[split_idx:]

    os.makedirs(args.output_dir, exist_ok=True)

    search_path = os.path.join(args.output_dir, "dataset_threshold_search.json")
    with open(search_path, 'w', encoding='utf-8') as f:
        json.dump({"len": len(search_samples), "samples": search_samples}, f, indent=4)

    test_path = os.path.join(args.output_dir, "dataset_final_test.json")
    with open(test_path, 'w', encoding='utf-8') as f:
        json.dump({"len": len(test_samples), "samples": test_samples}, f, indent=4)

    print(f"Search set: {len(search_samples)} samples -> {search_path}")
    print(f"Test set:   {len(test_samples)} samples -> {test_path}")


if __name__ == "__main__":
    main()
