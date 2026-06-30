import argparse
import json
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import random
import numpy as np


class RouterDataset(Dataset):
    def __init__(self, data_list, tokenizer, max_length=256):
        self.data_list = data_list
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]

        inst = item.get("instruction", "").strip()
        inp = item.get("input", "").strip()
        text = f"Question: {inp} | Task: {inst}" if inst else inp

        signals = item["training_signals"]
        soft_labels = torch.tensor(signals["soft_labels"], dtype=torch.float)
        weight = torch.tensor(signals["normalized_weight"], dtype=torch.float)

        inputs = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "soft_labels": soft_labels,
            "weight": weight
        }


def weighted_kl_loss(logits, targets, weights):
    log_probs = nn.functional.log_softmax(logits, dim=-1)
    epsilon = 1e-9
    log_targets = torch.log(targets + epsilon)
    per_sample_loss = torch.sum(targets * (log_targets - log_probs), dim=-1)
    weighted_loss = per_sample_loss * weights
    return weighted_loss.mean()


def main():
    parser = argparse.ArgumentParser(description="Train the Dynamic Router Model")
    parser.add_argument("--train_data_path", type=str, required=True, help="Router training set")
    parser.add_argument("--val_data_path", type=str, required=True, help="Router validation set")
    parser.add_argument("--output_dir", type=str, required=True, help="Best model save path")
    parser.add_argument("--model_name", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading training and validation sets...")
    with open(args.train_data_path, 'r', encoding='utf-8') as f:
        train_samples = json.load(f).get("samples", [])
    with open(args.val_data_path, 'r', encoding='utf-8') as f:
        val_samples = json.load(f).get("samples", [])

    print(f"Training samples: {len(train_samples)} | Validation samples: {len(val_samples)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=4)
    model.to(device)

    train_loader = DataLoader(RouterDataset(train_samples, tokenizer), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(RouterDataset(val_samples, tokenizer), batch_size=args.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

    os.makedirs(args.output_dir, exist_ok=True)

    best_val_loss = float('inf')
    best_epoch = 0

    print("\nStarting training with Best-Epoch strategy...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_train_loss = 0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]")

        for batch in train_bar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            soft_labels = batch["soft_labels"].to(device)
            weights = batch["weight"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            loss = weighted_kl_loss(outputs.logits, soft_labels, weights)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_train_loss += loss.item()
            train_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_train_loss = total_train_loss / len(train_loader)

        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                soft_labels = batch["soft_labels"].to(device)
                weights = batch["weight"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = weighted_kl_loss(outputs.logits, soft_labels, weights)
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)

        print(f"Epoch {epoch} Summary | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            print(f"   New best model found (Val Loss: {best_val_loss:.4f})! Saving...")
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)
        else:
            print(f"   No improvement (current best: Epoch {best_epoch} - {best_val_loss:.4f})")

    print(f"\nTraining complete!")
    print(f"Best model from epoch {best_epoch} saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
