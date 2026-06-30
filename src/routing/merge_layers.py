import json
import os
import argparse


def merge_layer_results(base_dir, layers, output_filename="merged_dataset.json"):
    merged_samples = []
    loaded_data = {}

    print(f"Scanning directory: {base_dir}")

    for layer in layers:
        file_path = os.path.join(base_dir, f"Layer_{layer}.json")
        if not os.path.exists(file_path):
            print(f"Error: File not found {file_path}")
            return

        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            loaded_data[str(layer)] = data.get("samples", data)
            print(f"Loaded Layer {layer}: {len(loaded_data[str(layer)])} samples")

    num_samples = len(loaded_data[str(layers[0])])
    for layer in layers:
        if len(loaded_data[str(layer)]) != num_samples:
            print(f"Error: Inconsistent sample counts across layer files!")
            return

    print(f"Merging {num_samples} samples across layers {layers}...")
    for i in range(num_samples):
        base_sample = loaded_data[str(layers[0])][i]
        merged_sample = {
            "instruction": base_sample.get("instruction", ""),
            "input": base_sample.get("input", ""),
            "output": base_sample.get("output", ""),
            "model_outputs": {},
            "metrics": {}
        }

        for layer in layers:
            layer_str = str(layer)
            current_layer_sample = loaded_data[layer_str][i]

            if layer_str in current_layer_sample.get("model_outputs", {}):
                merged_sample["model_outputs"][layer_str] = current_layer_sample["model_outputs"][layer_str]
            if layer_str in current_layer_sample.get("metrics", {}):
                merged_sample["metrics"][layer_str] = current_layer_sample["metrics"][layer_str]

        merged_samples.append(merged_sample)

    output_path = os.path.join(base_dir, output_filename)
    output_data = {
        "len": num_samples,
        "samples": merged_samples
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=4, ensure_ascii=False)

    print(f"Merged results saved to:\n   {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge layer inference results into a single dataset.")
    parser.add_argument("--base_dir", type=str, required=True, help="Directory containing Layer_X.json files")
    parser.add_argument("--layers", type=int, nargs='+', default=[14, 20, 26, 32], help="List of layers to merge")
    args = parser.parse_args()
    merge_layer_results(args.base_dir, args.layers)
