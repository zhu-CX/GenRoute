# GenRoute: Quality-Aware Dynamic Depth Routing for Efficient LLM Inference

GenRoute is a dynamic depth routing framework for efficient LLM inference. Instead of always running a full forward pass through all layers, GenRoute learns to **early-exit** at intermediate layers for easier samples, reducing latency and energy consumption while maintaining accuracy.

The system consists of two components:
1. **SoFT (Soft-layer Fine-Tuning)**: Trains the LLM with auxiliary losses at intermediate exit layers, enabling early-exit capability without architectural changes.
2. **Dynamic Router**: A lightweight MiniLM-based classifier that predicts the optimal exit layer for each input, trained with SW-Ranking soft labels that balance accuracy, confidence, and energy cost.

## Environment Requirements

- **Python**: >= 3.10
- **CUDA**: >= 11.8 (for GPU inference)
- **PyTorch**: >= 2.0.0
- **Core Dependencies**:
  - `transformers` >= 4.35.0
  - `peft` >= 0.6.0
  - `bitsandbytes` >= 0.41.0
  - `datasets` >= 2.14.0
  - `accelerate` >= 0.24.0
  - `sentence-transformers` >= 2.2.0

## Data Preparation

### ScienceQA

Place the ScienceQA dataset in `data/raw/scienceqa/`:

```
data/raw/scienceqa/
├── scienceq_train.json
├── scienceq_test.json
└── scienceq_validation.json
```

The JSON format should have `instruction`, `input`, and `output` fields per sample.

### MMLU / Alpaca

For other datasets, create corresponding config files in `configs/` and update `src/trainers/config.py` accordingly.

## Quick Start

### 1. Train the LLM with SoFT (Early Exit)

```bash
# Set your base model path
export BASE_MODEL_PATH=meta-llama/Llama-3.1-8B
export DATA_PATH=data/raw/scienceqa

# Run training
bash scripts/train_lora.sh
```

Or directly:

```bash
python -m src.trainers.train
```

### 2. Run Multi-Layer Inference

For each exit layer (e.g., 14, 20, 26, 32), run inference:

```bash
export BASE_MODEL=meta-llama/Llama-3.1-8B
export LORA_WEIGHTS=models/llm/config_1
export TEST_DATASET=data/raw/scienceqa/scienceq_test.json
export SAVE_DIR=outputs/config_1/scienceqa_test/epoch_10

# Run inference for each layer
for LAYER in 14 20 26 32; do
    EXIT_LAYER=$LAYER bash scripts/eval/batch_eval.sh
done
```

### 3. Run the Dynamic Routing Pipeline

```bash
# Step 0: Merge multi-layer results
bash scripts/route/0_merge_layers.sh

# Step 1: Generate soft labels for router training
bash scripts/route/1_generate_soft_labels.sh

# Step 2: Train the router model
bash scripts/route/2_train_router.sh

# Step 3: Search optimal threshold
bash scripts/route/3_search_threshold.sh

# Step 4: Run final blind test (set GOLDEN_THRESHOLD from step 3 results)
GOLDEN_THRESHOLD=0.26 bash scripts/route/4_final_test.sh
```

### 4. Full Pipeline (Automated)

```bash
bash scripts/run_full_pipeline.sh
```

## Inference / Evaluation

To evaluate a trained router on a test set:

```bash
python -m src.routing.final_test \
    --test_dataset outputs/config_1/scienceqa_validation/epoch_10/eval_split/dataset_final_test.json \
    --router_model_dir models/router/epoch_10/minilm_best_T1.0_A0.5 \
    --threshold 0.26 \
    --output_dir outputs/final_blind_test
```

## Project Structure

```
GenRoute/
├── configs/                  # Configuration files and prompt templates
├── data/
│   ├── raw/                  # Raw dataset files
│   └── processed/            # Preprocessed data (gitignored)
├── models/                   # Trained model weights (gitignored)
├── src/
│   ├── configs/              # Shared prompter and config utilities
│   ├── data/                 # Data loading and preprocessing
│   ├── models/               # Model architecture utilities (truncation)
│   ├── trainers/             # LoRA fine-tuning with SoFT early exit
│   ├── inference/            # Batch inference with resource profiling
│   ├── routing/              # Dynamic routing (soft labels, router, threshold)
│   └── utils/                # General utilities (logging, seeding)
├── scripts/                  # Shell scripts for training and evaluation
├── tests/                    # Unit tests
├── requirements.txt
├── .env.example
└── README.md
```

## Citation

```bibtex
@inproceedings{genroute2026,
  title={GenRoute: Quality-Aware Dynamic Depth Routing for Efficient LLM Inference},
  author={Chenxi Zhu and Xiaoao Zhu and Jie Ren and Feng Tian and Zhiqiang Li and Jie Zheng and Rui Cao},
  booktitle={Proceedings of the 2026 IEEE International Conference on Parallel and Distributed Systems (ICPADS)},
  year={2026}
}
```

## API Keys (for LLM Judge Evaluation)

The Alpaca evaluation scripts use LLM-as-a-Judge, which requires an API key:



See  for all available environment variables.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
