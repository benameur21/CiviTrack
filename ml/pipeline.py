"""
Step 6: End-to-End Hybrid Citizen Complaint Analysis Pipeline.

Combines all NLP pillars into one clean callable class (`ComplaintAnalyzer`):
1. Language Detection        (EN / FR / AR)
2. Category Classification   (Fine-tuned DistilBERT, with TF-IDF fallback)
3. Location Extraction (NER) (Regex + optional spaCy, refined by Groq)
4. Similar Complaints (IR)   (Multilingual SentenceTransformer + FAISS)
5. Priority & Action (Hybrid)(Deterministic risk rules + Groq LLM JSON reasoning)
6. Department Routing        (Auditable category -> department lookup table)

Usage:
    python ml/pipeline.py
    python ml/pipeline.py --text "There's been no public lighting in our street for three days, and it is becoming dangerous at night."
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ARTIFACTS_DIR = Path("ml/artifacts")
LABEL_MAP_PATH = ARTIFACTS_DIR / "label_map.json"
DISTILBERT_DIR = ARTIFACTS_DIR / "distilbert"
XLMR_DIR = ARTIFACTS_DIR / "xlmr"
BASELINE_PATH = ARTIFACTS_DIR / "baseline" / "tfidf_logreg.joblib"
FAISS_DIR = ARTIFACTS_DIR / "faiss"

DEFAULT_ACTIONS: dict[str, dict[str, str]] = {
    "Public lighting": {
        "Critical": "Emergency electrical crew dispatch and area safety cordoning",
        "High": "Inspection and maintenance within 24 hours",
        "Medium": "Schedule streetlight repair crew",
        "Low": "Log for routine lighting maintenance",
    },
    "Roads & sidewalks": {
        "Critical": "Immediate hazard barricading and emergency road repair",
        "High": "Urgent field inspection and temporary patching",
        "Medium": "Schedule paving or sidewalk repair",
        "Low": "Add to routine infrastructure maintenance list",
    },
    "Waste & sanitation": {
        "Critical": "Emergency hazardous waste cleanup",
        "High": "Priority sanitation pickup and site inspection",
        "Medium": "Schedule collection and cleaning crew",
        "Low": "Monitor and handle on next regular pickup",
    },
    "Water & plumbing": {
        "Critical": "Emergency shutoff and water main repair dispatch",
        "High": "Urgent leak inspection and pressure check",
        "Medium": "Schedule plumbing/water system inspection",
        "Low": "Routine water service review",
    },
    "Noise": {
        "Critical": "Immediate local enforcement dispatch",
        "High": "Priority noise inspection and warning",
        "Medium": "Log complaint and schedule follow-up monitoring",
        "Low": "Record for neighborhood noise trend review",
    },
    "Heating & housing": {
        "Critical": "Emergency housing safety inspection immediately",
        "High": "Urgent heating/building inspection within 24 hours",
        "Medium": "Notify building management and schedule inspection",
        "Low": "Document for routine housing compliance check",
    },
    "Parking & traffic": {
        "Critical": "Immediate traffic police dispatch to clear hazard",
        "High": "Priority traffic enforcement / signal repair",
        "Medium": "Schedule enforcement patrol",
        "Low": "Log for traffic monitoring",
    },
    "Parks & trees": {
        "Critical": "Emergency arborist dispatch to remove falling hazard",
        "High": "Urgent tree/branch safety inspection",
        "Medium": "Schedule pruning or park maintenance",
        "Low": "Add to seasonal parks maintenance schedule",
    },
}

STREET_REGEX = re.compile(
    r"\b([A-Za-z][a-zA-Z0-9'-]+(?:\s+[A-Za-z][a-zA-Z0-9'-]+){0,3}\s+"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Alley|Square|Plaza|Rue|Av|Quartier|Hay|Cité|Cite))\b",
    re.IGNORECASE,
)
# Lightweight multilingual preposition pattern (FR / EN / Tunisian Derja / Arabic)
LOC_PREP_REGEX = re.compile(
    r"\b(?:f|fi|dans(?:\s+la|\s+le)?|rue|avenue|in|at|near|في)\s+"
    r"([a-zA-Z\u0600-\u06FF'-]+(?:\s+[a-zA-Z\u0600-\u06FF'-]+){0,3}?)"
    r"(?=\s+(?:aaychekom|3aychek|please|svp|for|since|depuis|منذ|and|et|و|la|not|is|est|al9awou|men|m|ma)\b|[.,;!?]|$)",
    re.IGNORECASE,
)
STOP_LOCATIONS = {
    "our street", "my street", "the street", "the building", "our building",
    "the basement", "the hallway", "the corner", "our apartment", "the apartment",
    "la rue", "notre rue", "notre quartier", "le quartier", "شارعنا", "الشارع", "منزلنا",
    "night", "days", "three days", "3 days", "2 weeks", "two weeks", "week", "morning",
    "the morning", "dark", "danger", "urgent",
}
ZIP_REGEX = re.compile(r"\b\d{4,5}\b")
ARABIC_REGEX = re.compile(r"[\u0600-\u06FF]")

LOCATION_REQUIRED_CATEGORIES = {
    "Public lighting",
    "Roads & sidewalks",
    "Water & plumbing",
    "Waste & sanitation",
    "Parking & traffic",
    "Parks & trees",
    "Heating & housing",
}


def check_location_status(category: str, location: str | None) -> tuple[bool, bool]:
    """Return (location_required, location_missing) based on complaint category."""
    required = category in LOCATION_REQUIRED_CATEGORIES
    missing = required and not bool(location and str(location).strip())
    return required, missing

CRITICAL_KEYWORDS = [
    "gas leak", "fire", "live wire", "electrocut", "explosion", "collapsed",
    "emergency", "unconscious", "blocked ambulance", "major flood", "no heat in winter",
]
HIGH_KEYWORDS = [
    "dangerous", "unsafe", "dark", "three days", "3 days", "for days", "week",
    "flooding", "falling", "broken signal", "stuck on red", "wheelchair", "school",
    "hospital", "playground", "mold", "no heating", "no hot water", "brown water",
]
FRENCH_HINTS = {"le", "la", "les", "des", "une", "dans", "pour", "pas", "rue", "lumière", "panne", "eau", "depuis", "près", "avec", "nous", "vous", "plus", "est"}
DARJA_HINTS = {
    "jemaa", "jma3a", "famech", "mafamech", "dhaw", "dhwaw", "aaychekom", "3aychek",
    "aaychek", "al9awou", "dharouri", "tsall7ouh", "mochkel", "mochkla", "ayem",
    "barcha", "barsha", "yezzi", "tawwa", "tawa", "nheb", "bech", "chare3", "chare",
    "raw", "ma", "kima", "wallah", "khater", "5ater", "9bal", "3la", "w", "f", "fi",
    "sghira", "kbira", "blassa", "ziyeda", "mouch", "mch", "ken", "lli", "hedha", "haka",
    "fehmtech", "yakhi", "ya5i", "wa9tech", "elwaktech", "waktech", "7al", "bled",
    "arbi", "arbii", "kodem", "9odem", "beb", "gharbi", "gharbii", "keka", "soussa",
    "sfax", "monastir", "tounes", "chbik", "chnia", "win", "haw", "zah", "brabi",
    "yar7am", "yesser", "famma", "mte3", "ta3", "el",
}
ARABIZI_TOKEN_RE = re.compile(r"\b[a-zA-Z]+[235789][a-zA-Z0-9]*\b|\b[235789][a-zA-Z]+\b")


def load_dotenv_simple(env_path: Path = Path(".env")) -> None:
    """Minimal .env loader (avoids hard failure if python-dotenv isn't installed)."""
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(env_path)
    except ImportError:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def detect_language(text: str) -> str:
    if ARABIC_REGEX.search(text):
        return "ar"
    words = set(re.findall(r"[a-zA-Z0-9À-ÿ]+", text.lower()))
    darja_score = len(words & DARJA_HINTS) + len(ARABIZI_TOKEN_RE.findall(text))
    if darja_score >= 2:
        return "darja"
    if len(words & FRENCH_HINTS) >= 2:
        return "fr"
    return "en"


def extract_location_rules(text: str) -> str | None:
    found: list[str] = []
    for match in STREET_REGEX.findall(text):
        cleaned = " ".join(match.split())
        if cleaned.lower() not in STOP_LOCATIONS and cleaned not in found:
            found.append(cleaned)

    if not found:
        for match in LOC_PREP_REGEX.findall(text):
            cleaned = " ".join(match.split()).strip(" -'")
            if len(cleaned) >= 3 and cleaned.lower() not in STOP_LOCATIONS and cleaned not in found:
                # Filter out pure numbers or generic phrases containing "street/our/my"
                if any(tok in {"our", "my", "the", "a", "an", "notre", "mon", "ma"} for tok in cleaned.lower().split()):
                    continue
                if cleaned.isdigit():
                    continue
                found.append(cleaned)

    zip_match = ZIP_REGEX.findall(text)
    if zip_match:
        found.append(f"ZIP {zip_match[0]}")
    return ", ".join(found) if found else None


def score_priority_rules(text: str, similar_count: int) -> tuple[str, str]:
    low = text.lower()
    for kw in CRITICAL_KEYWORDS:
        if kw in low:
            return "Critical", f"Critical safety keyword detected: '{kw}'"

    reasons: list[str] = []
    matched_high = [kw for kw in HIGH_KEYWORDS if kw in low]
    if matched_high:
        reasons.append(f"Risk/duration cues: {', '.join(matched_high[:3])}")
    if similar_count >= 10:
        reasons.append(f"Recurring hotspot ({similar_count} similar complaints)")

    if matched_high or similar_count >= 10:
        return "High", "; ".join(reasons)
    if similar_count >= 4 or any(w in low for w in ["broken", "leak", "overflowing", "loud", "cracked"]):
        return "Medium", "Moderate service disruption reported"
    return "Low", "No immediate safety or recurrence cues detected"


class ComplaintAnalyzer:
    """Lazy-loading hybrid NLP pipeline for citizen complaints."""

    def __init__(self, use_groq: bool = True) -> None:
        load_dotenv_simple()
        meta = json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8"))
        self.categories: list[str] = meta["categories"]
        self.id2label: dict[int, str] = {int(k): v for k, v in meta["id2label"].items()}
        self.department_map: dict[str, str] = meta["department_map"]

        self._tokenizer = None
        self._classifier = None
        self._classifier_kind = "none"
        self._multi_tokenizer = None
        self._multi_classifier = None
        self._multi_kind = "none"
        self._embedder = None
        self._faiss_index = None
        self._faiss_meta: pd.DataFrame | None = None
        self._groq_client = None
        self.groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self.use_groq = use_groq

        self._load_classifier()
        self._load_multilingual_classifier()
        self._load_faiss()
        if self.use_groq:
            self._load_groq()

    def _load_multilingual_classifier(self) -> None:
        if (XLMR_DIR / "config.json").exists():
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self._device = getattr(self, "_device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
                self._multi_tokenizer = AutoTokenizer.from_pretrained(XLMR_DIR)
                self._multi_classifier = AutoModelForSequenceClassification.from_pretrained(XLMR_DIR).to(self._device)
                self._multi_classifier.eval()
                self._multi_kind = "xlm-roberta"
            except Exception as exc:
                print(f"[!] Could not load XLM-RoBERTa ({exc}); using DistilBERT + FAISS-RAG fallback.")

    def _load_classifier(self) -> None:
        if (DISTILBERT_DIR / "config.json").exists():
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self._tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_DIR)
                self._classifier = AutoModelForSequenceClassification.from_pretrained(DISTILBERT_DIR).to(self._device)
                self._classifier.eval()
                self._classifier_kind = "distilbert"
                return
            except Exception as exc:
                print(f"[!] Could not load DistilBERT ({exc}); falling back to baseline.")

        if BASELINE_PATH.exists():
            import joblib
            self._classifier = joblib.load(BASELINE_PATH)
            self._classifier_kind = "tfidf_logreg"

    def _load_faiss(self) -> None:
        index_path = FAISS_DIR / "complaints.index"
        meta_path = FAISS_DIR / "metadata.csv"
        cfg_path = FAISS_DIR / "config.json"
        if not (index_path.exists() and meta_path.exists() and cfg_path.exists()):
            return
        try:
            import faiss
            from sentence_transformers import SentenceTransformer

            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self._faiss_index = faiss.read_index(str(index_path))
            self._faiss_meta = pd.read_csv(meta_path)
            self._embedder = SentenceTransformer(cfg["model_name"])
        except Exception as exc:
            print(f"[!] Could not load FAISS index ({exc}); continuing without similarity search.")

    def _load_groq(self) -> None:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key or api_key == "your_groq_api_key_here":
            return
        try:
            from groq import Groq
            self._groq_client = Groq(api_key=api_key)
        except ImportError:
            print("[!] `groq` package not installed. Run: python -m pip install groq python-dotenv")

    def classify(self, text: str, language: str = "en") -> tuple[str, float, str]:
        # Language-routed dual model: FR / AR / Derja -> XLM-RoBERTa (when trained)
        if language in {"fr", "ar", "darja"} and self._multi_kind == "xlm-roberta":
            import torch
            enc = self._multi_tokenizer(
                text, truncation=True, padding=True, max_length=64, return_tensors="pt"
            )
            enc = {k: v.to(self._device) for k, v in enc.items()}
            with torch.no_grad():
                probs = torch.softmax(self._multi_classifier(**enc).logits[0], dim=-1)
                idx = int(probs.argmax().item())
                conf = float(probs[idx].item())
            return self.id2label[idx], round(conf, 4), self._multi_kind

        if self._classifier_kind == "distilbert":
            import torch
            enc = self._tokenizer(
                text, truncation=True, padding=True, max_length=64, return_tensors="pt"
            )
            enc = {k: v.to(self._device) for k, v in enc.items()}
            with torch.no_grad():
                probs = torch.softmax(self._classifier(**enc).logits[0], dim=-1)
                idx = int(probs.argmax().item())
                conf = float(probs[idx].item())
            return self.id2label[idx], round(conf, 4), self._classifier_kind

        if self._classifier_kind == "tfidf_logreg":
            probs = self._classifier.predict_proba([text])[0]
            idx = int(np.argmax(probs))
            return self.id2label[idx], round(float(probs[idx]), 4), self._classifier_kind

        return "Roads & sidewalks", 0.0, "none"

    def find_similar(self, text: str, top_k: int = 5, threshold: float = 0.50) -> dict[str, Any]:
        if self._faiss_index is None or self._embedder is None or self._faiss_meta is None:
            return {"count": 0, "top_matches": []}

        vec = self._embedder.encode(
            [text], normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)

        # Search top 50 candidates to count how many exceed similarity threshold
        search_k = min(50, self._faiss_index.ntotal)
        scores, idxs = self._faiss_index.search(vec, search_k)

        matches = []
        related_count = 0
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            if float(score) >= threshold:
                related_count += 1
                if len(matches) < top_k:
                    row = self._faiss_meta.iloc[int(idx)]
                    raw_loc = row.get("location_text", "")
                    loc_str = "" if pd.isna(raw_loc) else str(raw_loc).replace(".0", "")
                    matches.append(
                        {
                            "score": round(float(score), 3),
                            "text": str(row.get("text", "")),
                            "category": str(row.get("category", "")),
                            "location": loc_str or None,
                        }
                    )
        return {"count": related_count, "top_matches": matches}

    def _refine_with_groq(
        self,
        text: str,
        language: str,
        local_category: str,
        local_confidence: float,
        faiss_vote_category: str | None,
        rule_priority: str,
        rule_reason: str,
        similar_count: int,
        regex_location: str | None,
    ) -> dict[str, Any] | None:
        if self._groq_client is None:
            return None

        system_prompt = (
            "You are a multilingual municipal triage NLP assistant (supports English, French, Arabic, and Tunisian Derja / Arabizi). "
            "Return ONLY valid JSON with keys:\n"
            '  "category": one of ' + json.dumps(self.categories) + ",\n"
            '  "priority_level": one of ["Low", "Medium", "High", "Critical"],\n'
            '  "priority_reason": short 1-sentence reason,\n'
            '  "location": extracted city, town, neighborhood, street, landmark, or postal code '
            "(even if lowercase or in Arabizi/Derja after 'f', 'fi', 'dans', 'in', 'في', e.g. 'f kalaa sghira soussa' -> 'Kalaa Sghira, Sousse'), "
            "or null ONLY if genuinely not mentioned,\n"
            '  "suggested_action": concise actionable step (max 10 words).\n'
            "Use the local model and FAISS similar-complaint category as strong context, "
            "and prioritize meaning on free-text, code-switched, or non-English complaints."
        )
        user_payload = {
            "complaint_text": text,
            "detected_language": language,
            "local_model_category": local_category,
            "local_model_confidence": local_confidence,
            "faiss_neighbor_category": faiss_vote_category,
            "rule_priority": rule_priority,
            "rule_reason": rule_reason,
            "similar_complaints_count": similar_count,
            "regex_location": regex_location,
        }

        try:
            resp = self._groq_client.chat.completions.create(
                model=self.groq_model,
                temperature=0.1,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
            )
            content = resp.choices[0].message.content or "{}"
            data = json.loads(content)
            if data.get("category") not in self.categories:
                data["category"] = local_category
            if data.get("priority_level") not in {"Low", "Medium", "High", "Critical"}:
                data["priority_level"] = rule_priority
            return data
        except Exception as exc:
            print(f"[!] Groq API call failed ({exc}); using local + rule fallback.")
            return None

    def analyze(self, text: str) -> dict[str, Any]:
        cleaned = " ".join(text.strip().split())
        language = detect_language(cleaned)
        local_cat, local_conf, used_model = self.classify(cleaned, language=language)
        similar = self.find_similar(cleaned)
        rule_priority, rule_reason = score_priority_rules(cleaned, similar["count"])
        regex_location = extract_location_rules(cleaned)

        # Hybrid KNN vote from FAISS top matches when classifier confidence is low
        # (or when non-English input doesn't have the dedicated XLM-RoBERTa checkpoint loaded yet)
        faiss_vote_category: str | None = None
        if similar["top_matches"]:
            from collections import Counter
            votes = Counter(m["category"] for m in similar["top_matches"] if m.get("category"))
            if votes:
                faiss_vote_category = votes.most_common(1)[0][0]

        fused_category = local_cat
        category_source = used_model
        needs_rag_vote = local_conf < 0.70 or (language != "en" and used_model != "xlm-roberta")
        if faiss_vote_category and needs_rag_vote:
            fused_category = faiss_vote_category
            category_source = f"faiss_rag_fallback ({used_model}_conf={local_conf})"

        groq_result = self._refine_with_groq(
            text=cleaned,
            language=language,
            local_category=fused_category,
            local_confidence=local_conf,
            faiss_vote_category=faiss_vote_category,
            rule_priority=rule_priority,
            rule_reason=rule_reason,
            similar_count=similar["count"],
            regex_location=regex_location,
        )

        if groq_result:
            category = groq_result["category"]
            priority = groq_result["priority_level"]
            priority_reason = groq_result.get("priority_reason") or rule_reason
            location = groq_result.get("location") or regex_location
            suggested_action = groq_result.get("suggested_action") or DEFAULT_ACTIONS.get(
                category, {}
            ).get(priority, "Inspect and assign to department")
            llm_used = True
        else:
            category = fused_category
            priority = rule_priority
            priority_reason = rule_reason
            location = regex_location
            suggested_action = DEFAULT_ACTIONS.get(category, {}).get(
                priority, "Inspect and assign to department"
            )
            llm_used = False

        location_required, location_missing = check_location_status(category, location)

        return {
            "input_text": cleaned,
            "language": language,
            "complaint_category": category,
            "category_confidence": local_conf,
            "category_source": category_source,
            "priority_level": priority,
            "priority_reason": priority_reason,
            "responsible_department": self.department_map.get(category, "Municipal services"),
            "location": location,
            "location_required": location_required,
            "location_missing": location_missing,
            "similar_complaints": similar,
            "suggested_action": suggested_action,
            "engine": {
                "classifier": used_model,
                "multilingual_ready": self._multi_kind == "xlm-roberta",
                "faiss_enabled": self._faiss_index is not None,
                "groq_used": llm_used,
                "groq_model": self.groq_model if llm_used else None,
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Test end-to-end hybrid complaint pipeline.")
    parser.add_argument(
        "--text",
        type=str,
        default="There's been no public lighting in our street for three days, and it is becoming dangerous at night.",
    )
    parser.add_argument("--no-groq", action="store_true", help="Disable Groq LLM call (offline mode).")
    args = parser.parse_args()

    analyzer = ComplaintAnalyzer(use_groq=not args.no_groq)
    result = analyzer.analyze(args.text)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
