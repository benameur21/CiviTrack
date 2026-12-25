"""
Step 1: Prepare a 100% real municipal complaints dataset from NYC 311 Open Data.

Features:
- Downloads a balanced, real sample directly from the official NYC Open Data
  Socrata API (no API key required), OR loads a local CSV via --input-csv.
- Maps raw NYC 311 `complaint_type` values into 8 clean municipal categories
  (including Public Lighting, matching the project specification).
- Prevents data leakage: `text` contains only pre-triage descriptive fields
  (`descriptor` + `location_type`), NEVER `complaint_type`, `agency`, or
  `resolution_description`.
- Creates a stratified 70 / 15 / 15 train / val / test split saved under
  `ml/data/processed/`.

Usage:
    python ml/prepare_data.py
    python ml/prepare_data.py --per-category 3000
    python ml/prepare_data.py --input-csv ml/data/raw/nyc311.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from sklearn.model_selection import train_test_split

NYC_311_ENDPOINT = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"

# Mapping from clean project category -> real NYC 311 `complaint_type` values
CATEGORY_MAP: dict[str, list[str]] = {
    "Public lighting": [
        "Street Light Condition",
    ],
    "Roads & sidewalks": [
        "Street Condition",
        "Sidewalk Condition",
        "Curb Condition",
        "Damaged Tree",
    ],
    "Waste & sanitation": [
        "Dirty Condition",
        "Sanitation Condition",
        "Illegal Dumping",
        "Missed Collection (All Materials)",
        "Derelict Vehicles",
        "Litter Basket / Request",
    ],
    "Water & plumbing": [
        "Water System",
        "Sewer",
        "Plumbing",
        "WATER LEAK",
    ],
    "Noise": [
        "Noise - Residential",
        "Noise - Street/Sidewalk",
        "Noise - Commercial",
        "Noise - Vehicle",
        "Noise",
    ],
    "Heating & housing": [
        "HEAT/HOT WATER",
        "UNSANITARY CONDITION",
        "PAINT/PLASTER",
        "DOOR/WINDOW",
        "ELECTRIC",
    ],
    "Parking & traffic": [
        "Illegal Parking",
        "Blocked Driveway",
        "Traffic Signal Condition",
    ],
    "Parks & trees": [
        "Overgrown Tree/Branches",
        "Dead/Dying Tree",
        "New Tree Request",
        "Maintenance or Facility",
    ],
}

# Clean municipal department names (aligned with real NYC agencies)
DEPARTMENT_MAP: dict[str, str] = {
    "Public lighting": "Department of Transportation (Street Lighting)",
    "Roads & sidewalks": "Department of Transportation (Roads & Sidewalks)",
    "Waste & sanitation": "Department of Sanitation",
    "Water & plumbing": "Department of Environmental Protection",
    "Noise": "NYPD / Environmental Protection",
    "Heating & housing": "Housing Preservation & Development",
    "Parking & traffic": "NYPD / Traffic Enforcement",
    "Parks & trees": "Department of Parks & Recreation",
}

RAW_DIR = Path("ml/data/raw")
PROCESSED_DIR = Path("ml/data/processed")
ARTIFACTS_DIR = Path("ml/artifacts")


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return " ".join(str(value).strip().split())


def build_input_text(row: pd.Series) -> str:
    """
    Build the classifier input text strictly from pre-triage real fields.
    Avoids leaking `complaint_type`, `agency`, or `resolution_description`.
    """
    parts: list[str] = []
    descriptor = normalize_text(row.get("descriptor", ""))
    location_type = normalize_text(row.get("location_type", ""))
    if descriptor:
        parts.append(descriptor)
    if location_type and location_type.lower() not in {"other", "other (explain)", "n/a"}:
        parts.append(f"Location: {location_type}")
    return ". ".join(parts)


def build_location_text(row: pd.Series) -> str:
    pieces = [
        normalize_text(row.get("street_name", "")),
        normalize_text(row.get("borough", "")),
        normalize_text(row.get("incident_zip", "")),
    ]
    return ", ".join(p for p in pieces if p and p.lower() not in {"unspecified", "n/a"})


def fetch_category_from_api(
    category: str,
    complaint_types: list[str],
    limit: int,
    timeout: int = 45,
) -> list[dict]:
    """Fetch real rows for one category from NYC Open Data Socrata API."""
    quoted = ",".join(f"'{ct}'" for ct in complaint_types)
    where_clause = (
        f"complaint_type in ({quoted}) "
        "AND descriptor IS NOT NULL "
        "AND length(descriptor) > 3"
    )
    params = {
        "$select": (
            "unique_key,created_date,closed_date,agency,agency_name,"
            "complaint_type,descriptor,location_type,street_name,borough,"
            "incident_zip,status,resolution_description"
        ),
        "$where": where_clause,
        "$order": "created_date DESC",
        "$limit": limit,
    }
    resp = requests.get(NYC_311_ENDPOINT, params=params, timeout=timeout)
    resp.raise_for_status()
    rows = resp.json()
    for r in rows:
        r["category"] = category
    return rows


def download_dataset(per_category: int, out_raw_path: Path) -> pd.DataFrame:
    print(f"Downloading real NYC 311 data ({per_category} rows/category max)...")
    all_rows: list[dict] = []
    for category, types in CATEGORY_MAP.items():
        try:
            rows = fetch_category_from_api(category, types, limit=per_category)
            print(f"  - {category:<20} -> {len(rows):>5} rows")
            all_rows.extend(rows)
            time.sleep(0.4)
        except requests.RequestException as exc:
            print(f"  ! Failed to fetch '{category}': {exc}", file=sys.stderr)

    if not all_rows:
        raise RuntimeError(
            "Could not download any rows from NYC Open Data. "
            "Check your internet connection or pass --input-csv <path>."
        )

    df = pd.DataFrame(all_rows)
    out_raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_raw_path, index=False)
    print(f"Saved raw dataset to {out_raw_path} ({len(df)} rows)")
    return df


def load_local_csv(csv_path: Path) -> pd.DataFrame:
    print(f"Loading local CSV: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    # Normalize common Kaggle/NYC Open Data column names to snake_case
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    reverse_map: dict[str, str] = {}
    for cat, types in CATEGORY_MAP.items():
        for t in types:
            reverse_map[t.lower()] = cat

    df["category"] = df["complaint_type"].astype(str).str.strip().str.lower().map(reverse_map)
    df = df.dropna(subset=["category"]).copy()
    print(f"Matched {len(df)} rows into {df['category'].nunique()} categories")
    return df


def clean_and_format(df: pd.DataFrame, max_per_category: int | None = None) -> pd.DataFrame:
    df = df.copy()
    if "unique_key" in df.columns:
        df = df.drop_duplicates(subset=["unique_key"])

    df["text"] = df.apply(build_input_text, axis=1)
    df["location_text"] = df.apply(build_location_text, axis=1)
    df["department"] = df["category"].map(DEPARTMENT_MAP)

    # Filter empty / ultra-short texts
    df = df[df["text"].str.len() >= 4].copy()

    # Compute resolution time in hours (optional real SLA proxy)
    if "created_date" in df.columns and "closed_date" in df.columns:
        created = pd.to_datetime(df["created_date"], errors="coerce")
        closed = pd.to_datetime(df["closed_date"], errors="coerce")
        hours = (closed - created).dt.total_seconds() / 3600.0
        df["resolution_hours"] = hours.where((hours >= 0) & (hours <= 24 * 365))
    else:
        df["resolution_hours"] = pd.NA

    # Keep relevant columns only
    keep_cols = [
        c
        for c in [
            "unique_key",
            "text",
            "category",
            "department",
            "complaint_type",
            "descriptor",
            "location_type",
            "location_text",
            "street_name",
            "borough",
            "incident_zip",
            "status",
            "created_date",
            "resolution_hours",
        ]
        if c in df.columns
    ]
    df = df[keep_cols].copy()

    if max_per_category:
        sampled = [
            g.sample(n=min(len(g), max_per_category), random_state=42)
            for _, g in df.groupby("category", sort=True)
        ]
        df = pd.concat(sampled, ignore_index=True)

    # Shuffle deterministically
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df


def save_splits(df: pd.DataFrame, seed: int = 42) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    categories = sorted(df["category"].unique().tolist())
    label2id = {cat: idx for idx, cat in enumerate(categories)}
    id2label = {idx: cat for cat, idx in label2id.items()}
    df["label"] = df["category"].map(label2id)

    # 70% train / 15% val / 15% test (stratified)
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=seed, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=seed, stratify=temp_df["label"]
    )

    df.to_csv(PROCESSED_DIR / "complaints_all.csv", index=False)
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

    label_meta = {
        "categories": categories,
        "label2id": label2id,
        "id2label": id2label,
        "department_map": DEPARTMENT_MAP,
        "split_sizes": {
            "total": int(len(df)),
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
    }
    (ARTIFACTS_DIR / "label_map.json").write_text(
        json.dumps(label_meta, indent=2), encoding="utf-8"
    )

    print("\n=== Dataset Ready ===")
    print(f"Total: {len(df)} | Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print("\nClass distribution:")
    print(df["category"].value_counts().to_string())
    print(f"\nSaved splits to {PROCESSED_DIR}/")
    print(f"Saved label map to {ARTIFACTS_DIR / 'label_map.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare real NYC 311 dataset.")
    parser.add_argument(
        "--per-category",
        type=int,
        default=3000,
        help="Max real rows per category (default: 3000 -> ~24,000 total).",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Optional local NYC 311 CSV path (skips API download).",
    )
    parser.add_argument(
        "--raw-out",
        type=Path,
        default=RAW_DIR / "nyc311_raw.csv",
        help="Where to save downloaded raw CSV.",
    )
    args = parser.parse_args()

    if args.input_csv:
        raw_df = load_local_csv(args.input_csv)
    else:
        raw_df = download_dataset(per_category=args.per_category, out_raw_path=args.raw_out)

    clean_df = clean_and_format(raw_df, max_per_category=args.per_category)
    save_splits(clean_df)


if __name__ == "__main__":
    main()
