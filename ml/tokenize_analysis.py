"""
Step 2 (NLP Pillar 1): Tokenization Analysis — Word vs. Subword (WordPiece).

Compares:
1. Classical Word Tokenizer (regex lowercase word tokens, used in TF-IDF / BiLSTM baseline)
2. Subword Tokenizer (WordPiece from `distilbert-base-uncased`, used in Transformer)

Outputs:
- Console comparison table (vocab size, test OOV rate, sequence length stats, examples)
- ml/artifacts/tokenization_report.json
- ml/artifacts/token_length_distribution.png (if matplotlib is installed)

Usage:
    python ml/tokenize_analysis.py
    python ml/tokenize_analysis.py --model distilbert-base-uncased
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED_DIR = Path("ml/data/processed")
ARTIFACTS_DIR = Path("ml/artifacts")

WORD_RE = re.compile(r"[a-zA-Z0-9]+(?:'[a-zA-Z]+)?")


def word_tokenize(text: str) -> list[str]:
    return WORD_RE.findall(str(text).lower())


def length_stats(lengths: list[int]) -> dict[str, float]:
    arr = np.array(lengths, dtype=np.float32)
    return {
        "min": int(arr.min()),
        "mean": round(float(arr.mean()), 2),
        "median": round(float(np.median(arr)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "max": int(arr.max()),
    }


def analyze_word_tokenizer(train_texts: list[str], test_texts: list[str]) -> dict:
    train_tokens_per_doc = [word_tokenize(t) for t in train_texts]
    test_tokens_per_doc = [word_tokenize(t) for t in test_texts]

    counter: Counter[str] = Counter()
    for toks in train_tokens_per_doc:
        counter.update(toks)
    vocab = set(counter.keys())

    total_test_tokens = sum(len(t) for t in test_tokens_per_doc)
    oov_test_tokens = sum(1 for toks in test_tokens_per_doc for tok in toks if tok not in vocab)
    oov_rate = (oov_test_tokens / total_test_tokens * 100.0) if total_test_tokens else 0.0

    train_lengths = [len(t) for t in train_tokens_per_doc]
    test_lengths = [len(t) for t in test_tokens_per_doc]

    return {
        "tokenizer": "word_regex_lowercase",
        "vocab_size": len(vocab),
        "test_total_tokens": total_test_tokens,
        "test_oov_tokens": oov_test_tokens,
        "test_oov_rate_pct": round(oov_rate, 3),
        "train_length_stats": length_stats(train_lengths),
        "test_length_stats": length_stats(test_lengths),
        "top_15_tokens": counter.most_common(15),
        "_train_lengths": train_lengths,
    }


def analyze_subword_tokenizer(
    train_texts: list[str],
    test_texts: list[str],
    model_name: str,
) -> dict | None:
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print(
            "\n[!] `transformers` not installed yet — skipping WordPiece analysis.\n"
            "    Install with: python -m pip install transformers"
        )
        return None

    print(f"Loading subword tokenizer: {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_enc = tokenizer(train_texts, add_special_tokens=True, truncation=False)
    test_enc = tokenizer(test_texts, add_special_tokens=True, truncation=False)

    train_lengths = [len(ids) for ids in train_enc["input_ids"]]
    test_lengths = [len(ids) for ids in test_enc["input_ids"]]

    unk_id = tokenizer.unk_token_id
    total_test_tokens = sum(test_lengths)
    oov_test_tokens = sum(
        sum(1 for tid in ids if tid == unk_id) for ids in test_enc["input_ids"]
    )
    oov_rate = (oov_test_tokens / total_test_tokens * 100.0) if total_test_tokens else 0.0

    # Unique subword tokens seen in train
    train_unique = set()
    for ids in train_enc["input_ids"]:
        train_unique.update(ids)

    return {
        "tokenizer": f"wordpiece ({model_name})",
        "full_pretrained_vocab_size": int(tokenizer.vocab_size),
        "active_train_vocab_size": len(train_unique),
        "test_total_tokens": total_test_tokens,
        "test_oov_tokens": oov_test_tokens,
        "test_oov_rate_pct": round(oov_rate, 3),
        "train_length_stats": length_stats(train_lengths),
        "test_length_stats": length_stats(test_lengths),
        "_tokenizer": tokenizer,
        "_train_lengths": train_lengths,
    }


def save_plot(
    word_lengths: list[int],
    subword_lengths: list[int] | None,
    out_path: Path,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[!] `matplotlib` not installed — skipping histogram plot.")
        return

    fig, axes = plt.subplots(1, 2 if subword_lengths else 1, figsize=(11, 4.2))
    if not subword_lengths:
        axes = [axes]

    axes[0].hist(word_lengths, bins=range(0, max(word_lengths) + 2), color="#2563eb", alpha=0.8)
    axes[0].set_title("Word Tokenizer Sequence Lengths (Train)")
    axes[0].set_xlabel("Tokens per complaint")
    axes[0].set_ylabel("Count")
    axes[0].grid(axis="y", alpha=0.25)

    if subword_lengths:
        axes[1].hist(
            subword_lengths,
            bins=range(0, max(subword_lengths) + 2),
            color="#0d9488",
            alpha=0.8,
        )
        axes[1].set_title("WordPiece (DistilBERT) Sequence Lengths (Train)")
        axes[1].set_xlabel("Subword tokens (incl. [CLS]/[SEP])")
        axes[1].set_ylabel("Count")
        axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved histogram plot to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare word vs. subword tokenization.")
    parser.add_argument(
        "--model",
        type=str,
        default="distilbert-base-uncased",
        help="Hugging Face tokenizer to compare against word tokenization.",
    )
    args = parser.parse_args()

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    train_texts = train_df["text"].fillna("").astype(str).tolist()
    test_texts = test_df["text"].fillna("").astype(str).tolist()

    print(f"Loaded {len(train_texts)} train and {len(test_texts)} test complaints.")

    word_report = analyze_word_tokenizer(train_texts, test_texts)
    subword_report = analyze_subword_tokenizer(train_texts, test_texts, args.model)

    print("\n=== Tokenization Comparison ===")
    print(f"{'Metric':<28} {'Word (Regex)':>16}", end="")
    if subword_report:
        print(f" {'WordPiece':>16}")
    else:
        print()
    print("-" * (62 if subword_report else 45))

    rows = [
        ("Vocab size (train)", word_report["vocab_size"], subword_report["active_train_vocab_size"] if subword_report else None),
        ("Test total tokens", word_report["test_total_tokens"], subword_report["test_total_tokens"] if subword_report else None),
        ("Test OOV tokens", word_report["test_oov_tokens"], subword_report["test_oov_tokens"] if subword_report else None),
        ("Test OOV rate (%)", word_report["test_oov_rate_pct"], subword_report["test_oov_rate_pct"] if subword_report else None),
        ("Mean length (train)", word_report["train_length_stats"]["mean"], subword_report["train_length_stats"]["mean"] if subword_report else None),
        ("P95 length (train)", word_report["train_length_stats"]["p95"], subword_report["train_length_stats"]["p95"] if subword_report else None),
        ("P99 length (train)", word_report["train_length_stats"]["p99"], subword_report["train_length_stats"]["p99"] if subword_report else None),
        ("Max length (train)", word_report["train_length_stats"]["max"], subword_report["train_length_stats"]["max"] if subword_report else None),
    ]
    for label, w_val, s_val in rows:
        print(f"{label:<28} {str(w_val):>16}", end="")
        if subword_report:
            print(f" {str(s_val):>16}")
        else:
            print()

    # Side-by-side concrete examples (great for your academic report)
    sample_texts = test_texts[:3] + [
        "There's been no public lighting in our street for three days, and it is becoming dangerous at night."
    ]
    print("\n=== Side-by-Side Examples ===")
    examples = []
    for txt in sample_texts:
        w_toks = word_tokenize(txt)
        ex = {"text": txt, "word_tokens": w_toks}
        print(f"\nText: {txt}")
        print(f"  Word ({len(w_toks):>2}):      {w_toks}")
        if subword_report:
            sw_toks = subword_report["_tokenizer"].tokenize(txt)
            ex["subword_tokens"] = sw_toks
            print(f"  WordPiece ({len(sw_toks):>2}): {sw_toks}")
        examples.append(ex)

    # Save report JSON & plot
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    word_lengths = word_report.pop("_train_lengths")
    subword_lengths = None
    if subword_report:
        subword_lengths = subword_report.pop("_train_lengths")
        subword_report.pop("_tokenizer")

    save_plot(word_lengths, subword_lengths, ARTIFACTS_DIR / "token_length_distribution.png")

    report = {
        "word_tokenizer": word_report,
        "subword_tokenizer": subword_report,
        "examples": examples,
        "recommended_max_length": int(
            max(
                32,
                min(
                    128,
                    (
                        subword_report["train_length_stats"]["p99"]
                        if subword_report
                        else word_report["train_length_stats"]["p99"]
                    )
                    + 8,
                ),
            )
        ),
    }
    out_json = ARTIFACTS_DIR / "tokenization_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved JSON report to {out_json}")
    print(f"Recommended sequence max_length: {report['recommended_max_length']}")


if __name__ == "__main__":
    main()
