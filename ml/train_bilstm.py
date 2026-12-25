"""
Step 3B (Recurrent Sequential Model): Bidirectional LSTM (PyTorch).

Reads each complaint strictly as an ordered sequence of word tokens:
- Builds vocabulary from `train.csv` only (with <PAD>=0, <UNK>=1).
- Pads/truncates sequences to `max_length` (default: 32, justified by tokenization_report.json).
- Embedding -> 2-layer BiLSTM -> Masked Mean Pooling -> Dropout -> Linear head.
- Uses early stopping on validation Macro-F1.

Saves:
- ml/artifacts/bilstm/model.pt
- ml/artifacts/bilstm/vocab.json
- ml/artifacts/bilstm/metrics.json

Usage:
    python ml/train_bilstm.py
    python ml/train_bilstm.py --epochs 10 --max-length 32
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset

PROCESSED_DIR = Path("ml/data/processed")
OUT_DIR = Path("ml/artifacts/bilstm")
LABEL_MAP_PATH = Path("ml/artifacts/label_map.json")

WORD_RE = re.compile(r"[a-zA-Z0-9]+(?:'[a-zA-Z]+)?")
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def word_tokenize(text: str) -> list[str]:
    return WORD_RE.findall(str(text).lower())


def build_vocab(texts: list[str], min_freq: int = 2) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for txt in texts:
        counter.update(word_tokenize(txt))
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for tok, freq in counter.most_common():
        if freq >= min_freq:
            vocab[tok] = len(vocab)
    return vocab


def encode_text(text: str, vocab: dict[str, int], max_length: int) -> tuple[list[int], int]:
    tokens = word_tokenize(text)[:max_length]
    length = max(len(tokens), 1)
    ids = [vocab.get(tok, 1) for tok in tokens]
    if len(ids) < max_length:
        ids.extend([0] * (max_length - len(ids)))
    return ids, length


class ComplaintDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab: dict[str, int], max_length: int):
        self.items = [encode_text(t, vocab, max_length) for t in texts]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids, length = self.items[idx]
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(length, dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.dropout(self.embedding(input_ids))
        out, _ = self.lstm(emb)
        # Masked mean pooling over valid sequence tokens
        mask = (input_ids != 0).unsqueeze(-1).float()
        summed = (out * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / counts
        return self.fc(self.dropout(pooled))


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[int], list[int]]:
    model.eval()
    preds, targets = [], []
    for input_ids, lengths, labels in loader:
        input_ids = input_ids.to(device)
        lengths = lengths.to(device)
        logits = model(input_ids, lengths)
        preds.extend(logits.argmax(dim=1).cpu().tolist())
        targets.extend(labels.tolist())
    return targets, preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch BiLSTM sequence classifier.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-length", type=int, default=32)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--min-freq", type=int, default=2)
    args = parser.parse_args()

    set_seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    meta = json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8"))
    categories: list[str] = meta["categories"]
    num_classes = len(categories)

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    train_texts = train_df["text"].fillna("").astype(str).tolist()
    train_labels = train_df["label"].astype(int).tolist()
    val_texts = val_df["text"].fillna("").astype(str).tolist()
    val_labels = val_df["label"].astype(int).tolist()
    test_texts = test_df["text"].fillna("").astype(str).tolist()
    test_labels = test_df["label"].astype(int).tolist()

    vocab = build_vocab(train_texts, min_freq=args.min_freq)
    print(f"Built BiLSTM vocab: {len(vocab)} tokens (min_freq={args.min_freq})")

    train_loader = DataLoader(
        ComplaintDataset(train_texts, train_labels, vocab, args.max_length),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        ComplaintDataset(val_texts, val_labels, vocab, args.max_length),
        batch_size=args.batch_size,
    )
    test_loader = DataLoader(
        ComplaintDataset(test_texts, test_labels, vocab, args.max_length),
        batch_size=args.batch_size,
    )

    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        num_classes=num_classes,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    best_state = None
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for input_ids, lengths, labels in train_loader:
            input_ids = input_ids.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        y_val_true, y_val_pred = predict(model, val_loader, device)
        val_acc = accuracy_score(y_val_true, y_val_pred)
        val_f1 = f1_score(y_val_true, y_val_pred, average="macro")
        avg_loss = total_loss / max(len(train_loader), 1)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | "
            f"val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_seconds = time.perf_counter() - t0
    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    t1 = time.perf_counter()
    y_test_true, y_test_pred = predict(model, test_loader, device)
    infer_ms_per_100 = (time.perf_counter() - t1) / max(len(test_texts), 1) * 100.0 * 1000.0

    test_acc = accuracy_score(y_test_true, y_test_pred)
    test_f1 = f1_score(y_test_true, y_test_pred, average="macro")

    print("\n=== BiLSTM (Sequential) Test Results ===")
    print(f"Train time: {train_seconds:.2f}s | Infer: {infer_ms_per_100:.2f} ms / 100 complaints")
    print(f"Best Val Macro-F1: {best_val_f1:.4f}")
    print(f"Test -> Accuracy: {test_acc:.4f} | Macro-F1: {test_f1:.4f}")
    print(classification_report(y_test_true, y_test_pred, target_names=categories, digits=4))

    torch.save(
        {
            "state_dict": best_state,
            "config": {
                "vocab_size": len(vocab),
                "num_classes": num_classes,
                "embed_dim": args.embed_dim,
                "hidden_dim": args.hidden_dim,
                "max_length": args.max_length,
            },
        },
        OUT_DIR / "model.pt",
    )
    (OUT_DIR / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")

    metrics = {
        "model": "BiLSTM (2-layer, PyTorch)",
        "family": "Recurrent sequential (Word tokens)",
        "max_length": args.max_length,
        "vocab_size": len(vocab),
        "train_seconds": round(train_seconds, 3),
        "infer_ms_per_100": round(infer_ms_per_100, 3),
        "val_macro_f1": round(float(best_val_f1), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_macro_f1": round(float(test_f1), 4),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved BiLSTM checkpoint and metrics to {OUT_DIR}/")


if __name__ == "__main__":
    main()
