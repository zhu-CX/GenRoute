import argparse
import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description="Comprehensive System Evaluation for Dynamic Routing")
    parser.add_argument("--test_dataset", type=str, required=True, help="Path to the blind test dataset")
    parser.add_argument("--router_model_dir", type=str, required=True, help="Router model weights path")
    parser.add_argument("--threshold", type=float, required=True, help="Selected golden threshold")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save final results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading Router model...")
    tokenizer = AutoTokenizer.from_pretrained(args.router_model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.router_model_dir).to(device)
    model.eval()

    with open(args.test_dataset, 'r', encoding='utf-8') as f:
        samples = json.load(f).get("samples", [])
    total_samples = len(samples)

    indep_correct = {14: 0, 20: 0, 26: 0, 32: 0}

    rt_correct = 0
    rt_energy_sum = 0.0
    rt_latency_sum = 0.0
    rt_mem_sum = 0.0
    rt_ms_per_token_sum = 0.0
    exit_counts = {14: 0, 20: 0, 26: 0, 32: 0}

    bs_correct = 0
    bs_energy_sum = 0.0
    bs_latency_sum = 0.0
    bs_mem_sum = 0.0
    bs_ms_per_token_sum = 0.0

    print(f"Evaluating {total_samples} blind test samples (threshold T={args.threshold})...")

    with torch.no_grad():
        for sample in tqdm(samples):
            inst = sample.get("instruction", "").strip()
            inp = sample.get("input", "").strip()
            text = f"Question: {inp} | Task: {inst}" if inst else inp

            inputs = tokenizer(text, max_length=256, padding="max_length", truncation=True, return_tensors="pt").to(device)
            probs = torch.softmax(model(**inputs).logits, dim=-1).squeeze().cpu().numpy()

            metrics = sample.get("metrics", {})

            for layer in [14, 20, 26, 32]:
                if metrics.get(str(layer), {}).get("is_correct", False):
                    indep_correct[layer] += 1

            exit_layer = 32
            for idx, layer in enumerate([14, 20, 26]):
                if probs[idx] >= args.threshold:
                    exit_layer = layer
                    break

            exit_counts[exit_layer] += 1
            layer_key = str(exit_layer)

            if metrics.get(layer_key, {}).get("is_correct", False):
                rt_correct += 1
            rt_energy_sum += metrics.get(layer_key, {}).get("energy_joules", 0.0)
            rt_latency_sum += metrics.get(layer_key, {}).get("latency_sec", 0.0)
            rt_mem_sum += metrics.get(layer_key, {}).get("max_mem_gb", 0.0)
            rt_ms_per_token_sum += metrics.get(layer_key, {}).get("ms_per_token", 0.0)

            if metrics.get("32", {}).get("is_correct", False):
                bs_correct += 1
            bs_energy_sum += metrics.get("32", {}).get("energy_joules", 0.0)
            bs_latency_sum += metrics.get("32", {}).get("latency_sec", 0.0)
            bs_mem_sum += metrics.get("32", {}).get("max_mem_gb", 0.0)
            bs_ms_per_token_sum += metrics.get("32", {}).get("ms_per_token", 0.0)

    def safe_div(a, b):
        return a / b if b > 0 else 0.0

    acc_rt = (rt_correct / total_samples) * 100
    acc_bs = (bs_correct / total_samples) * 100
    diff_acc = acc_rt - acc_bs

    avg_latency_rt = safe_div(rt_latency_sum, total_samples)
    avg_latency_bs = safe_div(bs_latency_sum, total_samples)

    avg_energy_rt = safe_div(rt_energy_sum, total_samples)
    avg_energy_bs = safe_div(bs_energy_sum, total_samples)

    avg_mem_rt = safe_div(rt_mem_sum, total_samples)
    avg_mem_bs = safe_div(bs_mem_sum, total_samples)

    avg_ms_token_rt = safe_div(rt_ms_per_token_sum, total_samples)
    avg_ms_token_bs = safe_div(bs_ms_per_token_sum, total_samples)

    latency_saving = safe_div(avg_latency_bs - avg_latency_rt, avg_latency_bs) * 100
    energy_saving = safe_div(avg_energy_bs - avg_energy_rt, avg_energy_bs) * 100
    mem_saving = safe_div(avg_mem_bs - avg_mem_rt, avg_mem_bs) * 100
    speedup = safe_div(avg_ms_token_bs, avg_ms_token_rt)

    print("\n" + "=" * 80)
    print(f"End-to-End System Benchmark")
    print("=" * 80)
    print(f"Config: threshold={args.threshold}, samples={total_samples}")
    print("-" * 80)
    print("Standalone Layer Accuracy:")
    for layer in [14, 20, 26, 32]:
        acc = (indep_correct[layer] / total_samples) * 100
        print(f"  Layer {layer:<2}: {acc:>6.2f}%")
    print("-" * 80)
    print(f"Router Accuracy: {acc_rt:.2f}% | Baseline: {acc_bs:.2f}% | Diff: {diff_acc:+.2f}%")
    print("-" * 80)
    print(f"Avg Latency: Router {avg_latency_rt:.4f}s | Baseline {avg_latency_bs:.4f}s -> {latency_saving:.2f}% saved")
    print(f"Avg Energy:  Router {avg_energy_rt:.4f}J  | Baseline {avg_energy_bs:.4f}J  -> {energy_saving:.2f}% saved")
    print(f"Avg VRAM:    Router {avg_mem_rt:.4f}GB | Baseline {avg_mem_bs:.4f}GB -> {mem_saving:.2f}% saved")
    print(f"Speedup:     {speedup:.2f}x")
    print("-" * 80)
    print("Exit Distribution:")
    for layer in [14, 20, 26, 32]:
        pct = (exit_counts[layer] / total_samples) * 100
        print(f"  Layer {layer:<2}: {exit_counts[layer]:>4} ({pct:.2f}%)")
    print("=" * 80)

    os.makedirs(args.output_dir, exist_ok=True)
    report = {
        "config": {"threshold": args.threshold, "test_samples": total_samples},
        "standalone_accuracy": {str(l): (indep_correct[l] / total_samples) * 100 for l in [14, 20, 26, 32]},
        "metrics": {
            "accuracy": {"router": acc_rt, "baseline": acc_bs, "diff": diff_acc},
            "efficiency_per_query": {
                "avg_latency_sec": {"router": avg_latency_rt, "baseline": avg_latency_bs, "saving_percent": latency_saving},
                "avg_energy_joules": {"router": avg_energy_rt, "baseline": avg_energy_bs, "saving_percent": energy_saving},
                "avg_vram_gb": {"router": avg_mem_rt, "baseline": avg_mem_bs, "saving_percent": mem_saving},
                "avg_ms_per_token": {"router": avg_ms_token_rt, "baseline": avg_ms_token_bs, "speedup_ratio": speedup}
            }
        },
        "distribution": exit_counts
    }
    with open(os.path.join(args.output_dir, "final_system_benchmark.json"), 'w') as f:
        json.dump(report, f, indent=4)
    print(f"Report saved to: {os.path.join(args.output_dir, 'final_system_benchmark.json')}")


if __name__ == "__main__":
    main()
