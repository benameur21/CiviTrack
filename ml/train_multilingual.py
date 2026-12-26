"""
Optional Multilingual Classifier: Fine-tune `xlm-roberta-base` for FR / AR / Derja (and EN).

Uses the exact same 8 category labels from `ml/artifacts/label_map.json` so it plugs
directly into `ml/pipeline.py` as the language-routed companion to `DistilBERT`:
- `language == "en"`               -> DistilBERT (`ml/artifacts/distilbert/`)
- `language in {"fr","ar","darja"}` -> XLM-RoBERTa (`ml/artifacts/xlmr/`)
- low confidence (< 0.70)          -> FAISS-RAG majority vote fallback

Supports adding your own real French / Arabic / Tunisian Derja CSV via `--extra-csv`
(columns required: `text`, `category`).

Usage:
    python ml/train_multilingual.py --epochs 3 --batch-size 32
    python ml/train_multilingual.py --extra-csv ml/data/raw/fr_ar_derja.csv --epochs 4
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
OUT_DIR = Path("ml/artifacts/xlmr")
LABEL_MAP_PATH = Path("ml/artifacts/label_map.json")


class HFDataset(Dataset):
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
    parser = argparse.ArgumentParser(description="Fine-tune XLM-RoBERTa multilingual complaint classifier.")
    parser.add_argument("--model-name", type=str, default="xlm-roberta-base")
    parser.add_argument("--extra-csv", type=Path, default=None, help="Optional CSV with columns: text,category (FR/AR/Derja)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--max-train-samples", type=int, default=None)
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

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")[["text", "label"]]
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")[["text", "label"]]
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")[["text", "label"]]

    if args.max_train_samples and len(train_df) > args.max_train_samples:
        train_df = train_df.sample(n=args.max_train_samples, random_state=42).reset_index(drop=True)

    if args.extra_csv and args.extra_csv.exists():
        extra_df = pd.read_csv(args.extra_csv)
        extra_df["label"] = extra_df["category"].astype(str).str.strip().map(label2id)
        extra_df = extra_df.dropna(subset=["text", "label"])[["text", "label"]]
        extra_df["label"] = extra_df["label"].astype(int)
        print(f"Merged {len(extra_df)} extra multilingual rows from {args.extra_csv}")
        train_df = pd.concat([train_df, extra_df], ignore_index=True).sample(frac=1.0, random_state=42)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tok(df: pd.DataFrame) -> dict:
        return tokenizer(
            df["text"].fillna("").astype(str).tolist(),
            truncation=True,
            padding="max_length",
            max_length=args.max_length,
        )

    train_loader = DataLoader(HFDataset(tok(train_df), train_df["label"].tolist()), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(HFDataset(tok(val_df), val_df["label"].tolist()), batch_size=args.batch_size)
    test_loader = DataLoader(HFDataset(tok(test_df), test_df["label"].tolist()), batch_size=args.batch_size)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(categories),
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_val_f1 = -1.0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            if step % 25 == 0 or step == len(train_loader):
                print(
                    f"  Epoch {epoch}/{args.epochs} step {step}/{len(train_loader)} "
                    f"loss={total_loss / step:.4f} ({time.perf_counter() - t0:.0f}s)",
                    flush=True,
                )

        y_val_true, y_val_pred = evaluate(model, val_loader, device)
        val_f1 = f1_score(y_val_true, y_val_pred, average="macro")
        print(f"Epoch {epoch} done | val_macro_f1={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            model.save_pretrained(OUT_DIR)
            tokenizer.save_pretrained(OUT_DIR)

    train_seconds = time.perf_counter() - t0
    best_model = AutoModelForSequenceClassification.from_pretrained(OUT_DIR).to(device)
    y_test_true, y_test_pred = evaluate(best_model, test_loader, device)
    test_acc = accuracy_score(y_test_true, y_test_pred)
    test_f1 = f1_score(y_test_true, y_test_pred, average="macro")

    print("\n=== XLM-RoBERTa (Multilingual) Test Results ===")
    print(f"Train time: {train_seconds:.2f}s | Test Acc: {test_acc:.4f} | Macro-F1: {test_f1:.4f}")
    print(classification_report(y_test_true, y_test_pred, target_names=categories, digits=4))

    metrics = {
        "model": f"XLM-RoBERTa ({args.model_name})",
        "family": "Multilingual Transformer (SentencePiece)",
        "max_length": args.max_length,
        "train_samples": int(len(train_df)),
        "train_seconds": round(train_seconds, 3),
        "val_macro_f1": round(float(best_val_f1), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_macro_f1": round(float(test_f1), 4),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved multilingual model to {OUT_DIR}/")


if __name__ == "__main__":
    main()
