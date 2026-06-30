import argparse
import json
import os
import random


def main():
    parser = argparse.ArgumentParser(description="Split router training data into train/val sets")
    parser.add_argument("--input_file", type=str, required=True, help="Path to soft labels dataset")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--train_ratio", type=float, default=0.8, help="Ratio for training set")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)

    print(f"Loading: {args.input_file}")
    with open(args.input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = data.get("samples", [])
    print(f"Total samples with training signals: {len(samples)}")

    random.shuffle(samples)

    split_idx = int(len(samples) * args.train_ratio)
    train_samples = samples[:split_idx]
    val_samples = samples[split_idx:]

    os.makedirs(args.output_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(args.input_file))[0]

    train_path = os.path.join(args.output_dir, f"{base_name}_train.json")
    with open(train_path, 'w', encoding='utf-8') as f:
        json.dump({"len": len(train_samples), "samples": train_samples}, f, indent=4)

    val_path = os.path.join(args.output_dir, f"{base_name}_val.json")
    with open(val_path, 'w', encoding='utf-8') as f:
        json.dump({"len": len(val_samples), "samples": val_samples}, f, indent=4)

    print(f"Train set: {len(train_samples)} samples -> {train_path}")
    print(f"Val set:   {len(val_samples)} samples -> {val_path}")


if __name__ == "__main__":
    main()
