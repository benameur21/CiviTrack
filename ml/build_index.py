"""
Step 4B (Information Retrieval): Build Multilingual Dense Similarity Index (FAISS).

Encodes real NYC 311 complaints into dense embeddings using a multilingual
SentenceTransformer (`paraphrase-multilingual-MiniLM-L12-v2`), so incoming
complaints in English, French, OR Arabic can retrieve semantically similar complaints
(e.g., "12 related complaints").

Saves:
- ml/artifacts/faiss/complaints.index
- ml/artifacts/faiss/metadata.parquet (or .csv fallback)
- ml/artifacts/faiss/config.json

Usage:
    python ml/build_index.py
    python ml/build_index.py --max-docs 5000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED_DIR = Path("ml/data/processed")
OUT_DIR = Path("ml/artifacts/faiss")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS similarity index for complaints.")
    parser.add_argument(
        "--model-name",
        type=str,
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        help="Multilingual embedding model (supports EN / FR / AR).",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=6000,
        help="Number of real complaints to index (balanced sample; fast on CPU).",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    try:
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            f"Missing dependency: {exc}\n"
            "Install with: python -m pip install sentence-transformers faiss-cpu"
        ) from exc

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROCESSED_DIR / "train.csv")

    if args.max_docs and len(df) > args.max_docs:
        per_cat = max(1, args.max_docs // df["category"].nunique())
        parts = [
            g.sample(n=min(len(g), per_cat), random_state=42)
            for _, g in df.groupby("category", sort=True)
        ]
        df = pd.concat(parts, ignore_index=True)

    # Combine text + location for richer semantic matching
    docs = (
        df["text"].fillna("").astype(str)
        + np.where(
            df["location_text"].fillna("").astype(str).str.len() > 0,
            " | " + df["location_text"].fillna("").astype(str),
            "",
        )
    ).tolist()

    print(f"Encoding {len(docs)} real complaints with {args.model_name} ...")
    encoder = SentenceTransformer(args.model_name)
    embeddings = encoder.encode(
        docs,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Cosine similarity on L2-normalized vectors
    index.add(embeddings)

    faiss.write_index(index, str(OUT_DIR / "complaints.index"))

    meta_cols = [
        c
        for c in ["unique_key", "text", "category", "department", "location_text", "created_date"]
        if c in df.columns
    ]
    df[meta_cols].to_csv(OUT_DIR / "metadata.csv", index=False)

    cfg = {
        "model_name": args.model_name,
        "num_docs": int(len(df)),
        "embedding_dim": int(dim),
        "similarity_metric": "cosine (IndexFlatIP on normalized vectors)",
    }
    (OUT_DIR / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    print(f"\n=== FAISS Index Ready ===")
    print(f"Indexed {len(df)} complaints | dim={dim}")
    print(f"Saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
