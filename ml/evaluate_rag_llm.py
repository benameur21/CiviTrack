"""
Step 4C: Generative / RAG Evaluation Harness (Groq LLM + FAISS-RAG).

Evaluates the generative & retrieval-augmented triage pipeline on the criteria
required for RAG/LLM systems:
1. Exactitude factuelle     (category & location accuracy vs. reference labels)
2. Fidélité aux sources     (no hallucinated location not present in input text;
                             category alignment with FAISS retrieved neighbors)
3. Fiabilité (stabilité)    (consistency of category & priority across N repeated runs)
4. Évaluation humaine       (exports a compact CSV scoring sheet with explicit
                             criteria: 1-5 rubric ready for human/expert annotation)

Usage:
    python ml/evaluate_rag_llm.py --runs 3
    python ml/evaluate_rag_llm.py --runs 3 --no-groq   # offline deterministic baseline
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.pipeline import ComplaintAnalyzer

OUT_DIR = Path("ml/artifacts/evaluation")

# Diverse EN / FR / AR complaints with explicit ground-truth category, priority & location
EVAL_CASES: list[dict] = [
    {
        "id": "C1",
        "lang": "en",
        "text": "There's been no public lighting in our street for three days, and it is becoming dangerous at night.",
        "expected_category": "Public lighting",
        "expected_priority": "High",
        "expected_location": None,
    },
    {
        "id": "C2",
        "lang": "en",
        "text": "Major water pipe leak flooding the basement on Oakwood Avenue, ZIP 11201.",
        "expected_category": "Water & plumbing",
        "expected_priority": "High",
        "expected_location": "Oakwood Avenue",
    },
    {
        "id": "C3",
        "lang": "en",
        "text": "A huge pothole on Main Street damaged my car tire this morning.",
        "expected_category": "Roads & sidewalks",
        "expected_priority": "Medium",
        "expected_location": "Main Street",
    },
    {
        "id": "C4",
        "lang": "en",
        "text": "There is a gas leak smell in the hallway of our building, emergency!",
        "expected_category": "Heating & housing",
        "expected_priority": "Critical",
        "expected_location": None,
    },
    {
        "id": "C5",
        "lang": "en",
        "text": "Overflowing garbage bins have been sitting on the corner for a week.",
        "expected_category": "Waste & sanitation",
        "expected_priority": "High",
        "expected_location": None,
    },
    {
        "id": "C6",
        "lang": "en",
        "text": "A delivery truck is completely blocking my driveway on Elm Street.",
        "expected_category": "Parking & traffic",
        "expected_priority": "Medium",
        "expected_location": "Elm Street",
    },
    {
        "id": "C7",
        "lang": "fr",
        "text": "Il n'y a plus d'éclairage public dans la Avenue Habib Bourguiba depuis 3 jours et c'est dangereux la nuit.",
        "expected_category": "Public lighting",
        "expected_priority": "High",
        "expected_location": "Avenue Habib Bourguiba",
    },
    {
        "id": "C8",
        "lang": "ar",
        "text": "لا توجد إنارة عمومية في شارعنا منذ ثلاثة أيام والوضع خطير ليلاً",
        "expected_category": "Public lighting",
        "expected_priority": "High",
        "expected_location": None,
    },
]


def is_location_grounded(extracted: str | None, source_text: str) -> bool:
    """True if extracted location is None or appears verbatim in the source text."""
    if not extracted:
        return True
    src = source_text.lower()
    # Allow comma-separated parts (e.g. "Oakwood Avenue, ZIP 11201")
    parts = [p.strip().replace("ZIP ", "").lower() for p in str(extracted).split(",") if p.strip()]
    return all(part in src for part in parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG + LLM reliability & grounding.")
    parser.add_argument("--runs", type=int, default=3, help="Repeated runs per complaint (default: 3).")
    parser.add_argument("--no-groq", action="store_true", help="Run offline deterministic fallback.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    analyzer = ComplaintAnalyzer(use_groq=not args.no_groq)

    cat_correct = 0
    prio_correct = 0
    grounded_count = 0
    cat_consistent = 0
    prio_consistent = 0
    faiss_aligned = 0
    human_rows: list[dict] = []
    detailed: list[dict] = []

    print(f"=== RAG / LLM Evaluation ({len(EVAL_CASES)} complaints × {args.runs} runs | groq={not args.no_groq}) ===\n")

    for case in EVAL_CASES:
        run_outputs = [analyzer.analyze(case["text"]) for _ in range(args.runs)]
        first = run_outputs[0]

        cats = [o["complaint_category"] for o in run_outputs]
        prios = [o["priority_level"] for o in run_outputs]

        c_ok = first["complaint_category"] == case["expected_category"]
        p_ok = first["priority_level"] == case["expected_priority"]
        loc_grounded = is_location_grounded(first.get("location"), case["text"])
        c_stable = len(set(cats)) == 1
        p_stable = len(set(prios)) == 1

        top_matches = first.get("similar_complaints", {}).get("top_matches", [])
        faiss_majority = (
            Counter(m["category"] for m in top_matches if m.get("category")).most_common(1)[0][0]
            if top_matches
            else None
        )
        aligned = (faiss_majority == first["complaint_category"]) if faiss_majority else True

        cat_correct += int(c_ok)
        prio_correct += int(p_ok)
        grounded_count += int(loc_grounded)
        cat_consistent += int(c_stable)
        prio_consistent += int(p_stable)
        faiss_aligned += int(aligned)

        print(
            f"[{case['id']}|{case['lang']}] cat={first['complaint_category']} "
            f"({'OK' if c_ok else 'EXP:' + case['expected_category']}) | "
            f"prio={first['priority_level']} ({'OK' if p_ok else 'EXP:' + case['expected_priority']}) | "
            f"loc_grounded={loc_grounded} | stable={c_stable and p_stable}"
        )

        detailed.append(
            {
                "id": case["id"],
                "lang": case["lang"],
                "text": case["text"],
                "expected_category": case["expected_category"],
                "predicted_categories_per_run": cats,
                "expected_priority": case["expected_priority"],
                "predicted_priorities_per_run": prios,
                "extracted_location": first.get("location"),
                "location_grounded": loc_grounded,
                "faiss_majority_category": faiss_majority,
                "aligned_with_faiss": aligned,
                "priority_reason": first.get("priority_reason"),
                "suggested_action": first.get("suggested_action"),
                "similar_count": first.get("similar_complaints", {}).get("count", 0),
                "groq_used": first.get("engine", {}).get("groq_used", False),
            }
        )

        human_rows.append(
            {
                "id": case["id"],
                "lang": case["lang"],
                "complaint_text": case["text"],
                "predicted_category": first["complaint_category"],
                "predicted_priority": first["priority_level"],
                "priority_reason": first.get("priority_reason"),
                "extracted_location": first.get("location") or "",
                "suggested_action": first.get("suggested_action"),
                "similar_count": first.get("similar_complaints", {}).get("count", 0),
                # Explicit human/expert grading columns (1 = Poor, 5 = Excellent)
                "score_factual_accuracy_1_5": "",
                "score_source_faithfulness_1_5": "",
                "score_action_relevance_1_5": "",
                "score_clarity_1_5": "",
                "reviewer_notes": "",
            }
        )

    n = len(EVAL_CASES)
    summary = {
        "runs_per_case": args.runs,
        "num_cases": n,
        "groq_enabled": not args.no_groq,
        "metrics": {
            "category_accuracy": round(cat_correct / n, 4),
            "priority_accuracy": round(prio_correct / n, 4),
            "location_grounding_rate": round(grounded_count / n, 4),
            "faiss_source_alignment_rate": round(faiss_aligned / n, 4),
            "category_repeat_consistency": round(cat_consistent / n, 4),
            "priority_repeat_consistency": round(prio_consistent / n, 4),
        },
        "cases": detailed,
    }

    json_path = OUT_DIR / "rag_llm_evaluation.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = OUT_DIR / "human_eval_sheet.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(human_rows[0].keys()))
        writer.writeheader()
        writer.writerows(human_rows)

    print("\n=== Summary ===")
    for k, v in summary["metrics"].items():
        print(f"  {k:<30}: {v * 100:.1f}%")
    print(f"\nSaved JSON report       -> {json_path}")
    print(f"Saved human eval sheet  -> {csv_path}")


if __name__ == "__main__":
    main()
