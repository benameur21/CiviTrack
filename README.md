# CiviTrack — Intelligent Citizen Complaint Routing & Prioritization

**CiviTrack** is a full-stack applied NLP system that automatically analyzes natural-language citizen complaints (English, French, and Arabic), classifies the issue, estimates urgency with an explainable rationale, extracts locations, retrieves similar historical complaints, and routes each case to the appropriate municipal department.

> Built with a real **NYC 311 Service Requests** dataset (24,000 complaints across 8 categories), comparing **tokenization** (Word vs. WordPiece) and **sequential modeling** (`TF-IDF` baseline vs. `BiLSTM` vs. fine-tuned `DistilBERT`), enhanced by **multilingual FAISS-RAG retrieval** and **Groq LLM** reasoning.

---

## Architecture

```mermaid
flowchart LR
    UI["CiviTrack React UI<br/>(Citizen & Staff Views)"] --> API["FastAPI Backend<br/>(Auth + Security Middleware)"]
    API --> NLP["Hybrid NLP Pipeline<br/>(ml/pipeline.py)"]
    NLP --> D1["DistilBERT<br/>(Category Classifier)"]
    NLP --> D2["Multilingual FAISS<br/>(Similar Complaints & RAG Vote)"]
    NLP --> D3["Regex + Safety Rules<br/>(Location & Urgency)"]
    NLP --> D4["Groq LLM<br/>(Structured JSON Reasoning)"]
    API --> DB["SQLite / SQLAlchemy<br/>(Users & Complaints)"]
```

## Key Features

- **Tokenization Study (`ml/tokenize_analysis.py`):** Word regex vs. `DistilBERT` WordPiece comparison (vocabulary size, OOV rate, sequence-length histograms).
- **Sequential Modeling Progression:**
  - Non-sequential baseline: `TF-IDF (1–2 n-grams) + LogisticRegression / LinearSVC`
  - Recurrent sequential model: 2-layer PyTorch `BiLSTM` with padded sequences & masked mean pooling
  - Attention sequential model: Fine-tuned `DistilBERT` (`WordPiece` + self-attention)
- **Multilingual FAISS-RAG Hybrid Fallback:** Uses `paraphrase-multilingual-MiniLM-L12-v2` + `FAISS` cosine search to find related past complaints (EN/FR/AR) and provide a majority-vote category prior when `DistilBERT` confidence is low (`< 0.70`).
- **Explainable Priority & Action:** Combines deterministic safety/recurrence rules with **Groq** structured JSON reasoning (with full offline fallback).
- **Role-Based Auth & Middleware:** Centralized `AuthMiddleware` (PBKDF2-SHA256 + HMAC-signed Bearer tokens), `SecurityHeadersMiddleware`, and distinct **Citizen** vs. **Staff/Admin** interfaces.

## Benchmark Results (NYC 311 — 24,000 real complaints)

| Model | Family | Train Time | Infer / 100 | Test Macro-F1 |
|---|---|---:|---:|---:|
| TF-IDF + LogisticRegression | Non-sequential | `0.19s` | `0.44 ms` | `0.9986` |
| TF-IDF + LinearSVC | Non-sequential | `2.16s` | `0.41 ms` | `0.9986` |
| BiLSTM (2-layer, PyTorch) | Recurrent sequential | `13.27s` | `4.13 ms` | `0.9994` |
| DistilBERT (fine-tuned) | Attention sequential | `188.89s` | `95.67 ms` | **`1.0000`** |

> **Academic insight:** NYC 311 `descriptor` fields are standardized templates (`vocab = 291`), causing high train/test template overlap. Run `python ml/evaluate.py` to generate `model_comparison.png`, `confusion_matrices.png`, and the **unseen free-text generalization benchmark** comparing all models honestly.

---

## Project Structure

```text
citizen-complaint-nlp/
├── ml/
│   ├── prepare_data.py        # Fetch/clean real NYC 311 dataset & stratified 70/15/15 split
│   ├── tokenize_analysis.py   # Word vs. WordPiece tokenization analysis & histograms
│   ├── train_baseline.py      # TF-IDF + LogisticRegression / LinearSVC
│   ├── train_bilstm.py        # 2-layer PyTorch BiLSTM sequence classifier
│   ├── train_transformer.py   # Fine-tuned DistilBERT sequence classifier
│   ├── evaluate.py            # Overlap diagnostics, free-text test, confusion matrices
│   ├── build_index.py         # Multilingual sentence-transformers + FAISS index
│   ├── pipeline.py            # End-to-end hybrid analyzer (DistilBERT + FAISS + Rules + Groq)
│   └── requirements.txt
├── backend/
│   ├── app/
│   │   ├── auth.py            # PBKDF2 hashing & HMAC-signed Bearer tokens
│   │   ├── middleware.py      # AuthMiddleware & SecurityHeadersMiddleware
│   │   ├── db.py              # SQLite / SQLAlchemy models (users, complaints)
│   │   └── main.py            # FastAPI routes
│   └── requirements.txt
├── frontend/                  # React (Vite) CiviTrack web app
├── .env.example
└── .gitignore
```

---

## Quick Start

### 1. Environment & ML Pipeline
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r ml\requirements.txt
python -m pip install -r backend\requirements.txt

# Configure environment (optional Groq API key; offline fallback works without it)
Copy-Item .env.example .env

# Run the ML/NLP pipeline
python ml\prepare_data.py
python ml\tokenize_analysis.py
python ml\train_baseline.py
python ml\train_bilstm.py
python ml\train_transformer.py --epochs 3 --batch-size 64
python ml\evaluate.py
python ml\build_index.py --max-docs 6000
python ml\pipeline.py
```

### 2. Start Backend (Terminal 1, `.venv` active)
```powershell
uvicorn backend.app.main:app --reload --port 8000
```
API docs: `http://localhost:8000/docs`

### 3. Start Frontend (Terminal 2)
```powershell
cd frontend
npm install
npm run dev
```
Open: `http://localhost:5173`

### Demo Accounts (Auto-seeded on startup)
| Role | Email | Password |
|---|---|---|
| **Staff / Admin** | `admin@city.gov` | `admin123` |
| **Citizen** | `citizen@city.gov` | `citizen123` |

## API Endpoints

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| `GET` | `/api/health` | Public | Engine status (classifier, FAISS, Groq) |
| `POST` | `/api/auth/register` | Public | Create citizen account |
| `POST` | `/api/auth/login` | Public | Sign in & obtain Bearer token |
| `GET` | `/api/auth/me` | Authenticated | Current user profile |
| `POST` | `/api/analyze` | Authenticated | Analyze & route a complaint |
| `GET` | `/api/complaints` | Authenticated | List complaints (citizens see own; staff see all) |
| `PATCH` | `/api/complaints/{id}` | Staff / Admin | Override priority or status |
| `GET` | `/api/analytics` | Staff / Admin | Queue KPIs & offline model benchmarks |

## Security Notes
- Never commit `.env` or `backend/complaints.db` (both are gitignored).
- Set a strong random `AUTH_SECRET_KEY` before deploying beyond local development.
