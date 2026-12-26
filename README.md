# 🏛️ CiviTrack — Intelligent Citizen Complaint Routing & Prioritization

**CiviTrack** is a full-stack applied NLP platform that analyzes natural-language citizen complaints (**English, French, Arabic, and Tunisian Derja / Arabizi**), recommends a municipal category and department, scores urgency with an explainable rationale, extracts or pins locations on an interactive map, retrieves similar historical complaints, and maintains a real administrative audit trail.

> 📊 Built on a **100% real NYC 311 Service Requests** historical benchmark (24,000 complaints across 8 categories — clearly distinguished from live local municipal reports), comparing **tokenization** (Word vs. WordPiece) and **sequential modeling** (`TF-IDF` baseline vs. `BiLSTM` vs. fine-tuned `DistilBERT` + language-routed `XLM-RoBERTa`), enhanced with **multilingual FAISS-RAG retrieval** and **Groq LLM** reasoning.

---

## ✨ Key Features

- 🌐 **Multilingual & RTL UI:** Full **EN / FR / AR** interface with RTL layout support, plus **Tunisian Derja / Arabizi** detection.
- 📝 **Complete Citizen Submission:** Free-text description, structured address, **interactive Leaflet / OpenStreetMap pin picker**, optional category override, photo upload (`PNG`/`JPG`/`WEBP`, max 5 MB), live language preview, and inline confirmation.
- 📍 **Admin Geographic Intelligence Map:** Category-coded & priority-sized markers (pulsing ring for `Critical`), density heatmap (`leaflet.heat`), neighborhood/department/priority filters, and clickable **Geographic Hotspots**.
- 🔔 **Notification Center & Detailed Tracking:** Real-time unread bell badge with targeted citizen notifications per changed field (status, expected date, staff response, resolution description, after-resolution photo), plus a 4-step progress stepper and **before/after photos**.
- 🧾 **Real Audit Trail:** Timestamped `audit_logs` table recording submission and every staff override, displayed directly in the complaint Detail Drawer.
- 🔒 **Production-Minded Security:** `bcrypt` salted hashing, `HS256` JWT in **`HttpOnly; SameSite=Lax` cookies**, sentinel `protect` / `require_admin` guards, `RateLimitMiddleware` (`429 + Retry-After`), `Content-Security-Policy` headers, auth-protected uploads, and fail-fast prod secret validation.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    UI["CiviTrack React UI<br/>(Citizen & Admin Views · Light/Dark)"] --> API["FastAPI Backend<br/>(AuthMiddleware · SecurityHeaders)"]
    API --> NLP["Hybrid NLP Pipeline<br/>(ml/pipeline.py)"]
    NLP --> D1["DistilBERT<br/>(Category Classifier)"]
    NLP --> D2["Multilingual FAISS<br/>(Similar Complaints & RAG Vote)"]
    NLP --> D3["Regex + Safety Rules<br/>(Location & Urgency)"]
    NLP --> D4["Groq LLM API<br/>(Structured JSON Reasoning)"]
    API --> DB["SQLite / SQLAlchemy<br/>(bcrypt + HS256 JWT)"]
```

---

## 🚀 1. Execution Instructions

### Prerequisites
- **Python 3.12** (64-bit recommended for prebuilt Windows wheels)
- **Node.js 18+** (for the React + Vite frontend)
- *(Optional)* NVIDIA GPU with CUDA 12.8 for faster Transformer training (CPU fallback supported)
- *(Optional)* Free [Groq API key](https://console.groq.com/) (pipeline falls back cleanly to local rules + FAISS-RAG when unset)

### Environment Setup
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r ml\requirements.txt
python -m pip install -r backend\requirements.txt
python -m pip install -r requirements-dev.txt

Copy-Item .env.example .env
# Edit .env and optionally set GROQ_API_KEY, GROQ_MODEL, AUTH_SECRET_KEY
```

### Run the Offline NLP / ML Pipeline
```powershell
# 1. Fetch real NYC 311 data & build stratified 70/15/15 split
python ml\prepare_data.py --per-category 3000

# 2. Tokenization study (Word regex vs. WordPiece)
python ml\tokenize_analysis.py --model distilbert-base-uncased

# 3. Train non-sequential baseline, recurrent BiLSTM, and Transformer
python ml\train_baseline.py
python ml\train_bilstm.py --epochs 8 --batch-size 64 --max-length 32
python ml\train_transformer.py --epochs 3 --batch-size 64 --max-length 64

# 4. Evaluate models, template overlap, free-text benchmark & confusion matrices
python ml\evaluate.py

# 5. Build multilingual FAISS similarity index
python ml\build_index.py --max-docs 6000

# 6. Test end-to-end hybrid analyzer (add --no-groq for strictly offline mode)
python ml\pipeline.py --text "There's been no public lighting in our street for three days, and it is becoming dangerous at night."
```

### Run the Automated Test Suite
```powershell
python -m pytest -v
```

### Run the Full-Stack Web App
**Terminal 1 — FastAPI Backend (`.venv` active):**
```powershell
uvicorn backend.app.main:app --reload --port 8000
```
API docs: `http://localhost:8000/docs`

**Terminal 2 — React Frontend:**
```powershell
cd frontend
npm install
npm run dev
```
Web app: `http://localhost:5173`

**Seeded Local Demo Accounts** *(auto-created in `backend/complaints.db` on startup using `bcrypt` hashing)*:
| Role | Email | Password |
|---|---|---|
| **Admin** | `admin@city.gov` | `admin123` |
| **Citizen** | `citizen@city.gov` | `citizen123` |

*(No demo credentials are exposed in frontend source code.)*

---

## 📦 2. Dependencies & Versions

### ML / NLP (`ml/requirements.txt`)
| Package | Version Constraint | Purpose |
|---|---|---|
| `numpy` | `>=1.26` | Numerical computation |
| `pandas` | `>=2.2` | Data loading, cleaning, splitting |
| `scikit-learn` | `>=1.5` | TF-IDF, LogReg, LinearSVC, splits, metrics |
| `matplotlib` | `>=3.9` | Token length & comparison plots |
| `seaborn` | `>=0.13` | Confusion matrix heatmaps |
| `joblib` | `>=1.4` | Baseline model serialization |
| `torch` | `>=2.3` | BiLSTM & Transformer training/inference |
| `transformers` | `>=4.44` | `DistilBERT` model & WordPiece tokenizer |
| `datasets` | `>=2.20` | Hugging Face dataset utilities |
| `accelerate` | `>=0.34` | Training acceleration utilities |
| `sentence-transformers` | `>=3.0` | Multilingual dense embeddings |
| `spacy` | `>=3.7` | Optional NER utilities |
| `faiss-cpu` | `>=1.8` | Dense cosine similarity index |
| `groq` | `>=0.11` | Groq LLM API client |
| `python-dotenv` | `>=1.0` | `.env` configuration loader |
| `requests` | `>=2.32` | NYC Open Data API download |
| `tqdm` | `>=4.66` | Progress bars |

### Backend (`backend/requirements.txt`) & Dev (`requirements-dev.txt`)
| Package | Version Constraint | Purpose |
|---|---|---|
| `fastapi` | `>=0.115` | REST API framework |
| `uvicorn[standard]` | `>=0.30` | ASGI server |
| `pydantic` | `>=2.9` | Request/response validation |
| `sqlalchemy` | `>=2.0` | SQLite ORM |
| `bcrypt` | `>=4.2` | Salted password hashing |
| `PyJWT` | `>=2.9` | `HS256` JWT signing & verification |
| `pytest` | `>=8.3` | Automated unit & integration tests |
| `httpx` | `>=0.27` | FastAPI `TestClient` transport |

### Frontend (`frontend/package.json`)
| Package | Version Constraint | Purpose |
|---|---|---|
| `react` / `react-dom` | `^18.3.1` | UI framework |
| `vite` | `^5.4.8` | Dev server & bundler |
| `@vitejs/plugin-react` | `^4.3.1` | React JSX transform |

*(Reference environment used for reported runs: Windows 11, Python `3.12`, NVIDIA GeForce RTX 5060 with CUDA `12.8`, `torch 2.16.0`.)*

---

## 📊 3. Dataset Acquisition

- **Source:** Official **NYC 311 Service Requests** (NYC Open Data Socrata API)
  - Endpoint: `https://data.cityofnewyork.us/resource/erm2-nwe9.json` (public, no API key required)
  - Local CSV fallback: `python ml\prepare_data.py --input-csv ml\data\raw\nyc311_raw.csv`
- **Sampling & Categories:** Up to `3,000` most recent records per category (`24,000` total) mapped into **8 balanced classes**:
  `Public lighting`, `Roads & sidewalks`, `Waste & sanitation`, `Water & plumbing`, `Noise`, `Heating & housing`, `Parking & traffic`, `Parks & trees`.
- **Leakage Prevention:** Model input `text` strictly concatenates pre-triage fields (`descriptor` + `location_type`). Post-triage/label fields (`complaint_type`, `agency`, `resolution_description`) are **never** included in `text`.
- **Split:** Stratified **70% train / 15% validation / 15% test** (`16,800 / 3,600 / 3,600`).
- **Retrieval Date:** `2026-12-25` *(because the API queries `ORDER BY created_date DESC`, exact rows pulled at a later date will differ unless reusing the saved `ml/data/raw/nyc311_raw.csv`)*.

---

## 🔁 4. Reproducibility Configuration

### Random Seeds
| Script | Seed(s) Fixed | Scope |
|---|---|---|
| `ml/prepare_data.py` | `42` | Sampling, shuffling, stratified `train_test_split` |
| `ml/train_baseline.py` | `42` | `LogisticRegression(random_state=42)`, `LinearSVC(random_state=42)` |
| `ml/train_bilstm.py` | `42` | `random`, `numpy`, `torch.manual_seed`, `torch.cuda.manual_seed_all` |
| `ml/train_transformer.py` | `42` | `numpy`, `torch.manual_seed`, optional train subsampling |
| `ml/build_index.py` | `42` | Balanced document sampling before encoding |

### Model Identifiers & Hyperparameters
| Component | Model ID / Architecture | Key Hyperparameters |
|---|---|---|
| **Word Tokenizer** | Regex `[a-zA-Z0-9]+(?:'[a-zA-Z]+)?` | Lowercase, `min_freq=2` (BiLSTM vocab: `291` tokens) |
| **Subword Tokenizer** | `distilbert-base-uncased` (WordPiece) | Vocab `30,522`, special tokens `[CLS]`/`[SEP]` |
| **Baseline (LogReg)** | `TfidfVectorizer` + `LogisticRegression` | `ngram_range=(1, 2)`, `sublinear_tf=True`, `min_df=2`, `max_iter=1000` |
| **Baseline (SVM)** | `TfidfVectorizer` + `LinearSVC` | `ngram_range=(1, 2)`, `sublinear_tf=True`, `min_df=2` |
| **BiLSTM** | 2-layer PyTorch BiLSTM + Masked Mean Pool | `embed_dim=128`, `hidden_dim=128`, `dropout=0.3`, `max_length=32`, `epochs=8`, `batch_size=64`, `AdamW(lr=1e-3)`, `clip_grad_norm=1.0` |
| **Transformer** | `distilbert-base-uncased` (fine-tuned) | `max_length=64` (inference) / `32–64` (train), `epochs=3`, `batch_size=64`, `AdamW(lr=3e-5, weight_decay=0.01)`, linear warmup `10%`, `clip_grad_norm=1.0` |
| **Dense Retrieval** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` + `FAISS IndexFlatIP` | `max_docs=6000`, `batch_size=64`, L2-normalized vectors (cosine similarity), `threshold=0.50`, `search_k=50`, `top_k=5` |
| **Hybrid RAG Fallback** | Majority vote of FAISS top-5 neighbors | Triggered when `language != "en"` **or** `local_conf < 0.70` |

### Groq LLM Prompt & API Reproducibility Notice
- **Provider / Model ID:** Groq Cloud API — `openai/gpt-oss-120b` *(alternative tested in account list: `qwen/qwen3.8-27b`)*
- **Date of Use Recorded:** `2026-12-25`
- **Decoding Params:** `temperature=0.1`, `response_format={"type": "json_object"}`
- **System Prompt (`ml/pipeline.py`):**
  > *"You are a municipal triage NLP assistant. Return ONLY valid JSON with keys: `category` (one of the 8 project categories), `priority_level` (`Low`, `Medium`, `High`, `Critical`), `priority_reason` (short 1-sentence reason), `location` (extracted street/area/landmark string or null), `suggested_action` (concise actionable step, max 10 words). Use the local model and FAISS similar-complaint category as strong context, and prioritize meaning on free-text or non-English complaints."*

> **Exact Reproducibility Limitation:** Hosted commercial/cloud LLM APIs (Groq) can update model weights, quantization, or deprecate model IDs over time. Exact token-for-token reproduction of Groq-generated phrasing is therefore **not guaranteed**. To reproduce deterministic local outputs without external API variance, run `python ml\pipeline.py --no-groq`.

---

## 📈 5. Reported Benchmark Results

Measured on the stratified NYC 311 test split (`3,600` complaints, RTX 5060 CUDA, `2026-12-25`):

| Model | Family | Train Time | Infer / 100 | Test Accuracy | Test Macro-F1 |
|---|---|---:|---:|---:|---:|
| TF-IDF + LogisticRegression | Non-sequential | `0.19s` | `0.44 ms` | `0.9986` | `0.9986` |
| TF-IDF + LinearSVC | Non-sequential | `2.16s` | `0.41 ms` | `0.9986` | `0.9986` |
| BiLSTM (2-layer, PyTorch) | Recurrent sequential | `13.27s` | `4.13 ms` | `0.9994` | `0.9994` |
| DistilBERT (fine-tuned) | Attention sequential | `188.89s` | `95.67 ms` | **`1.0000`** | **`1.0000`** |

> **Methodological Note:** Because NYC 311 `descriptor` values come from standardized templates (BiLSTM vocab size: `291` tokens), train/test splits share high exact-text overlap. `ml/evaluate.py` therefore reports both **template overlap diagnostics**, **confusion matrices** (`confusion_matrices.png`), and an **unseen free-text generalization benchmark** (`16` natural-language citizen complaints).

---

## 🔒 6. Security & Project Structure

- **Auth:** `bcrypt` salted password hashing, stateless `HS256` JWT tokens (`7`-day TTL), sentinel `protect` / `require_admin` dependencies, `AuthMiddleware`, and `SecurityHeadersMiddleware`.
- **Do not commit:** `.env`, `backend/complaints.db`, `ml/data/`, `ml/artifacts/` (all listed in `.gitignore`). Set a strong random `AUTH_SECRET_KEY` before deploying beyond local development.

```text
citizen-complaint-nlp/
├── ml/                     # Data prep, tokenization study, TF-IDF/BiLSTM/DistilBERT/XLM-R, eval, FAISS, hybrid pipeline
├── backend/app/            # FastAPI routes, SQLAlchemy DB, bcrypt/JWT HttpOnly auth, audit logs, notifications, rate limit & CSP
├── frontend/src/           # React + Vite CiviTrack UI (EN/FR/AR+RTL, Light/Dark, Map Picker, Admin Geo Map, Notifications)
├── tests/                  # Offline pytest suite (NLP helpers, Derja, location flags, bcrypt/JWT, RBAC, audit logs)
├── requirements-dev.txt    # pytest & httpx
├── .env.example            # Environment variable template
└── README.md
```

---

## 👩‍💻 Author

**Islem Ben Ameur**  
*Data Science & AI Engineer*
