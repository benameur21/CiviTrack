"""
Step 3C (Attention Sequential Model): Fine-tuned DistilBERT (Hugging Face).

Uses WordPiece subword tokenization and self-attention over the full sequence.
Default max_length=64 easily covers 100% of training complaints (~18 tokens max)
plus longer free-text citizen complaints at inference time.

Saves:
- ml/artifacts/distilbert/  (best model + tokenizer checkpoint)
- ml/artifacts/distilbert/metrics.json

Usage:
    python ml/train_transformer.py
    python ml/train_transformer.py --epochs 3 --batch-size 16 --max-length 64
    python ml/train_transformer.py --max-train-samples 4000  # quick CPU sanity run
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

PROCESSED_DIR = Path("ml/data/processed")
OUT_DIR = Path("ml/artifacts/distilbert")
LABEL_MAP_PATH = Path("ml/artifacts/label_map.json")


class HFComplaintDataset(Dataset):
    def __init__(self, encodings: dict, labels: list[int]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: torch.tensor(v[idx], dtype=torch.long) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[int], list[int]]:
    model.eval()
    preds, targets = [], []
    for batch in loader:
        labels = batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        preds.extend(logits.argmax(dim=1).cpu().tolist())
        targets.extend(labels.tolist())
    return targets, preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT sequence classifier.")
    parser.add_argument("--model-name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Optional cap for fast CPU runs (e.g. 4000). Leave unset for full train split.",
    )
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Model: {args.model_name}")

    meta = json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8"))
    categories: list[str] = meta["categories"]
    id2label = {int(k): v for k, v in meta["id2label"].items()}
    label2id = {k: int(v) for k, v in meta["label2id"].items()}

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    if args.max_train_samples and len(train_df) > args.max_train_samples:
        train_df = train_df.sample(n=args.max_train_samples, random_state=42).reset_index(drop=True)
        print(f"Subsampled train split to {len(train_df)} rows for faster training.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tok(df: pd.DataFrame) -> dict:
        return tokenizer(
            df["text"].fillna("").astype(str).tolist(),
            truncation=True,
            padding="max_length",
            max_length=args.max_length,
        )

    train_loader = DataLoader(
        HFComplaintDataset(tok(train_df), train_df["label"].astype(int).tolist()),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        HFComplaintDataset(tok(val_df), val_df["label"].astype(int).tolist()),
        batch_size=args.batch_size,
    )
    test_loader = DataLoader(
        HFComplaintDataset(tok(test_df), test_df["label"].astype(int).tolist()),
        batch_size=args.batch_size,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(categories),
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    best_val_f1 = -1.0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            if step % 20 == 0 or step == len(train_loader):
                elapsed = time.perf_counter() - t0
                print(
                    f"  Epoch {epoch}/{args.epochs} step {step}/{len(train_loader)} "
                    f"loss={total_loss / step:.4f} ({elapsed:.0f}s elapsed)",
                    flush=True,
                )

        y_val_true, y_val_pred = evaluate(model, val_loader, device)
        val_acc = accuracy_score(y_val_true, y_val_pred)
        val_f1 = f1_score(y_val_true, y_val_pred, average="macro")
        print(f"Epoch {epoch} done | val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            model.save_pretrained(OUT_DIR)
            tokenizer.save_pretrained(OUT_DIR)

    train_seconds = time.perf_counter() - t0

    # Reload best checkpoint for final test evaluation
    best_model = AutoModelForSequenceClassification.from_pretrained(OUT_DIR).to(device)
    t1 = time.perf_counter()
    y_test_true, y_test_pred = evaluate(best_model, test_loader, device)
    infer_ms_per_100 = (time.perf_counter() - t1) / max(len(test_df), 1) * 100.0 * 1000.0

    test_acc = accuracy_score(y_test_true, y_test_pred)
    test_f1 = f1_score(y_test_true, y_test_pred, average="macro")

    print("\n=== DistilBERT (Transformer Sequential) Test Results ===")
    print(f"Train time: {train_seconds:.2f}s | Infer: {infer_ms_per_100:.2f} ms / 100 complaints")
    print(f"Best Val Macro-F1: {best_val_f1:.4f}")
    print(f"Test -> Accuracy: {test_acc:.4f} | Macro-F1: {test_f1:.4f}")
    print(classification_report(y_test_true, y_test_pred, target_names=categories, digits=4))

    metrics = {
        "model": f"DistilBERT ({args.model_name})",
        "family": "Transformer sequential (WordPiece subwords)",
        "max_length": args.max_length,
        "train_samples": int(len(train_df)),
        "train_seconds": round(train_seconds, 3),
        "infer_ms_per_100": round(infer_ms_per_100, 3),
        "val_macro_f1": round(float(best_val_f1), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_macro_f1": round(float(test_f1), 4),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved DistilBERT checkpoint and metrics to {OUT_DIR}/")


if __name__ == "__main__":
    main()
