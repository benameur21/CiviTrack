"""
Step 4: Comprehensive Evaluation, Diagnostics & Academic Report Plots.

Why this script matters:
Our NYC 311 `descriptor` texts come from standardized templates, so random
stratified splits share many exact strings between train and test.
This script reports:
1. Side-by-side comparison of all trained models (TF-IDF LogReg, LinearSVC, BiLSTM, DistilBERT)
2. Train/Test exact-text overlap diagnostic (explains why accuracy is ~99.9-100%!)
3. Generalization test on FREE-TEXT natural citizen complaints (unseen phrasing)
   -> clearly shows where pretrained subword Transformers beat bag-of-words & small-vocab BiLSTM!
4. Confusion matrix PNGs + model comparison bar chart under `ml/artifacts/evaluation/`.

Usage:
    python ml/evaluate.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

PROCESSED_DIR = Path("ml/data/processed")
ARTIFACTS_DIR = Path("ml/artifacts")
OUT_DIR = ARTIFACTS_DIR / "evaluation"
LABEL_MAP_PATH = ARTIFACTS_DIR / "label_map.json"

WORD_RE = re.compile(r"[a-zA-Z0-9]+(?:'[a-zA-Z]+)?")

# Realistic unseen free-text citizen complaints (outside NYC 311 dropdown templates)
FREE_TEXT_BENCHMARK: list[tuple[str, str]] = [
    ("There's been no public lighting in our street for three days, and it is becoming dangerous at night.", "Public lighting"),
    ("Two lamp posts near the elementary school stopped working after the storm.", "Public lighting"),
    ("The streetlight flickers all night outside my window and then goes completely dark.", "Public lighting"),
    ("A huge pothole on the main avenue damaged my car tire this morning.", "Roads & sidewalks"),
    ("The sidewalk tiles are cracked and uneven, making it unsafe for wheelchairs.", "Roads & sidewalks"),
    ("Overflowing garbage bins have been sitting on the corner for a week and smell terrible.", "Waste & sanitation"),
    ("Someone dumped old furniture and construction debris in the alley behind our building.", "Waste & sanitation"),
    ("Brown muddy water is coming out of the kitchen tap and the pressure dropped suddenly.", "Water & plumbing"),
    ("There is a major water pipe leak flooding the basement and hallway.", "Water & plumbing"),
    ("Our upstairs neighbors play loud bass music past 3 AM every weekend.", "Noise"),
    ("Heavy jackhammer construction noise started before 6 AM right next to the hospital.", "Noise"),
    ("We have had no heating or hot water in the apartment since yesterday evening.", "Heating & housing"),
    ("Black mold is spreading on the bedroom ceiling and the landlord refuses to fix it.", "Heating & housing"),
    ("A delivery truck is completely blocking my driveway and I cannot get my car out.", "Parking & traffic"),
    ("The traffic light at the intersection is stuck on red in all directions.", "Parking & traffic"),
    ("A large dead tree branch is hanging over the playground and could fall anytime.", "Parks & trees"),
]


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int, embed_dim: int = 128, hidden_dim: int = 128, num_layers: int = 2, dropout: float = 0.3):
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

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb = self.dropout(self.embedding(input_ids))
        out, _ = self.lstm(emb)
        mask = (input_ids != 0).unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc(self.dropout(pooled))


def predict_bilstm(texts: list[str], ckpt_dir: Path, categories: list[str]) -> list[str]:
    vocab = json.loads((ckpt_dir / "vocab.json").read_text(encoding="utf-8"))
    ckpt = torch.load(ckpt_dir / "model.pt", map_location="cpu")
    cfg = ckpt["config"]
    model = BiLSTMClassifier(
        vocab_size=cfg["vocab_size"],
        num_classes=cfg["num_classes"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    max_len = cfg["max_length"]

    encoded = []
    for t in texts:
        toks = WORD_RE.findall(str(t).lower())[:max_len]
        ids = [vocab.get(tok, 1) for tok in toks]
        ids.extend([0] * (max_len - len(ids)))
        encoded.append(ids)

    with torch.no_grad():
        logits = model(torch.tensor(encoded, dtype=torch.long))
        preds = logits.argmax(dim=1).tolist()
    return [categories[i] for i in preds]


def predict_distilbert(texts: list[str], ckpt_dir: Path, id2label: dict[int, str], max_length: int = 64) -> list[str]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir)
    model.eval()

    enc = tokenizer(texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits
        preds = logits.argmax(dim=1).tolist()
    return [id2label[i] for i in preds]


def check_template_overlap(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    train_unique = set(train_df["text"].fillna("").astype(str).tolist())
    test_texts = test_df["text"].fillna("").astype(str).tolist()
    seen_in_train = sum(1 for t in test_texts if t in train_unique)
    overlap_pct = seen_in_train / max(len(test_texts), 1) * 100.0
    test_unique = set(test_texts)
    unseen_unique = len(test_unique - train_unique)

    print("\n=== Dataset Diagnostic: Train/Test Template Overlap ===")
    print(f"Unique texts in train: {len(train_unique)}")
    print(f"Unique texts in test:  {len(test_unique)} ({unseen_unique} unseen in train)")
    print(f"Test rows whose EXACT text appeared in train: {seen_in_train}/{len(test_texts)} ({overlap_pct:.2f}%)")
    if overlap_pct > 90:
        print(
            "  -> Insight: High template overlap explains why accuracy is ~99.9-100%.\n"
            "     Always pair NYC 311 test accuracy with the FREE-TEXT generalization test below!"
        )
    return {
        "train_unique_texts": len(train_unique),
        "test_unique_texts": len(test_unique),
        "test_unseen_unique_texts": unseen_unique,
        "test_exact_overlap_count": seen_in_train,
        "test_exact_overlap_pct": round(overlap_pct, 2),
    }


def save_plots(comparison: list[dict], free_text_results: dict[str, dict], categories: list[str]) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[!] matplotlib not installed — skipping plots.")
        return

    names = [m["model"] for m in comparison]
    nyc_f1 = [m["test_macro_f1"] for m in comparison]
    ft_acc = [free_text_results.get(m["model"], {}).get("accuracy", 0.0) for m in comparison]

    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    b1 = ax.bar(x - w / 2, nyc_f1, width=w, label="NYC 311 Test Macro-F1 (template)", color="#2563eb")
    b2 = ax.bar(x + w / 2, ft_acc, width=w, label="Free-Text Generalization Accuracy (unseen)", color="#0d9488")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Template Test vs. Unseen Free-Text Generalization")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    out_path = OUT_DIR / "model_comparison.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved comparison chart to {out_path}")


def save_confusion_matrices(
    y_true: list[int],
    model_preds: dict[str, list[int]],
    categories: list[str],
) -> None:
    if not model_preds:
        return
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("[!] matplotlib/seaborn not installed — skipping confusion matrices.")
        return

    n = len(model_preds)
    fig, axes = plt.subplots(1, n, figsize=(5.8 * n, 5.2))
    if n == 1:
        axes = [axes]

    short_labels = [c.replace(" & ", "/\n") for c in categories]
    for ax, (name, y_pred) in zip(axes, model_preds.items()):
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(categories))))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=short_labels,
            yticklabels=short_labels,
            ax=ax,
        )
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.tick_params(axis="x", rotation=40, labelsize=7.5)
        ax.tick_params(axis="y", rotation=0, labelsize=7.5)

    plt.suptitle("Confusion Matrices — NYC 311 Test Split", fontsize=13, y=1.02)
    plt.tight_layout()
    out_path = OUT_DIR / "confusion_matrices.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved confusion matrices chart to {out_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8"))
    categories: list[str] = meta["categories"]
    id2label = {int(k): v for k, v in meta["id2label"].items()}
    label2id = {k: int(v) for k, v in meta["label2id"].items()}

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
    test_texts = test_df["text"].fillna("").astype(str).tolist()
    y_test_true = test_df["label"].astype(int).tolist()

    overlap_info = check_template_overlap(train_df, test_df)

    comparison: list[dict] = []
    baseline_metrics_path = ARTIFACTS_DIR / "baseline" / "metrics.json"
    bilstm_metrics_path = ARTIFACTS_DIR / "bilstm" / "metrics.json"
    distil_metrics_path = ARTIFACTS_DIR / "distilbert" / "metrics.json"

    if baseline_metrics_path.exists():
        comparison.extend(json.loads(baseline_metrics_path.read_text(encoding="utf-8")))
    if bilstm_metrics_path.exists():
        comparison.append(json.loads(bilstm_metrics_path.read_text(encoding="utf-8")))
    if distil_metrics_path.exists():
        comparison.append(json.loads(distil_metrics_path.read_text(encoding="utf-8")))

    # Generate test-split predictions for confusion matrices
    cm_preds: dict[str, list[int]] = {}
    if (ARTIFACTS_DIR / "baseline" / "tfidf_logreg.joblib").exists():
        pipe = joblib.load(ARTIFACTS_DIR / "baseline" / "tfidf_logreg.joblib")
        cm_preds["TF-IDF + LogReg"] = [int(i) for i in pipe.predict(test_texts)]
    if (ARTIFACTS_DIR / "bilstm" / "model.pt").exists():
        preds_lbl = predict_bilstm(test_texts, ARTIFACTS_DIR / "bilstm", categories)
        cm_preds["BiLSTM"] = [label2id[lbl] for lbl in preds_lbl]
    if (ARTIFACTS_DIR / "distilbert" / "config.json").exists():
        # Batch predict DistilBERT to keep memory low
        batch_preds: list[int] = []
        bs = 128
        for i in range(0, len(test_texts), bs):
            preds_lbl = predict_distilbert(test_texts[i : i + bs], ARTIFACTS_DIR / "distilbert", id2label)
            batch_preds.extend(label2id[lbl] for lbl in preds_lbl)
        cm_preds["DistilBERT"] = batch_preds

    save_confusion_matrices(y_test_true, cm_preds, categories)

    # Free-text generalization benchmark
    ft_texts = [t for t, _ in FREE_TEXT_BENCHMARK]
    ft_true = [lbl for _, lbl in FREE_TEXT_BENCHMARK]
    ft_results: dict[str, dict] = {}

    print("\n=== Unseen Free-Text Generalization Benchmark (16 real-style complaints) ===")
    if (ARTIFACTS_DIR / "baseline" / "tfidf_logreg.joblib").exists():
        pipe = joblib.load(ARTIFACTS_DIR / "baseline" / "tfidf_logreg.joblib")
        preds = [id2label[int(i)] for i in pipe.predict(ft_texts)]
        acc = accuracy_score(ft_true, preds)
        ft_results["TF-IDF + LogisticRegression"] = {"accuracy": round(float(acc), 4), "preds": preds}
        print(f"  TF-IDF + LogisticRegression -> {sum(p == y for p, y in zip(preds, ft_true))}/{len(ft_true)} ({acc:.1%})")

    if (ARTIFACTS_DIR / "baseline" / "tfidf_linearsvc.joblib").exists():
        pipe = joblib.load(ARTIFACTS_DIR / "baseline" / "tfidf_linearsvc.joblib")
        preds = [id2label[int(i)] for i in pipe.predict(ft_texts)]
        acc = accuracy_score(ft_true, preds)
        ft_results["TF-IDF + LinearSVC"] = {"accuracy": round(float(acc), 4), "preds": preds}
        print(f"  TF-IDF + LinearSVC          -> {sum(p == y for p, y in zip(preds, ft_true))}/{len(ft_true)} ({acc:.1%})")

    if (ARTIFACTS_DIR / "bilstm" / "model.pt").exists():
        preds = predict_bilstm(ft_texts, ARTIFACTS_DIR / "bilstm", categories)
        acc = accuracy_score(ft_true, preds)
        ft_results["BiLSTM (2-layer, PyTorch)"] = {"accuracy": round(float(acc), 4), "preds": preds}
        print(f"  BiLSTM (2-layer, PyTorch)   -> {sum(p == y for p, y in zip(preds, ft_true))}/{len(ft_true)} ({acc:.1%})")

    if (ARTIFACTS_DIR / "distilbert" / "config.json").exists():
        preds = predict_distilbert(ft_texts, ARTIFACTS_DIR / "distilbert", id2label)
        model_label = json.loads(distil_metrics_path.read_text(encoding="utf-8"))["model"]
        acc = accuracy_score(ft_true, preds)
        ft_results[model_label] = {"accuracy": round(float(acc), 4), "preds": preds}
        print(f"  {model_label:<27} -> {sum(p == y for p, y in zip(preds, ft_true))}/{len(ft_true)} ({acc:.1%})")

    save_plots(comparison, ft_results, categories)

    summary = {
        "template_overlap": overlap_info,
        "nyc311_test_comparison": comparison,
        "free_text_generalization": {
            k: v["accuracy"] for k, v in ft_results.items()
        },
        "free_text_details": [
            {
                "text": text,
                "true_category": true_lbl,
                "predictions": {name: res["preds"][i] for name, res in ft_results.items()},
            }
            for i, (text, true_lbl) in enumerate(FREE_TEXT_BENCHMARK)
        ],
    }
    out_json = OUT_DIR / "evaluation_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full evaluation summary to {out_json}")


if __name__ == "__main__":
    main()
