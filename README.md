# Citizen Complaint NLP System

Applied NLP system for automated analysis, classification, urgency scoring, similarity search, and department routing of citizen complaints.

## Architecture & Methodology
- **Tokenization study**: Word/n-gram (`TF-IDF`) vs. subword (`WordPiece` / `DistilBERT`).
- **Sequential modeling (`modélisation séquentielle`)**:
  1. Non-sequential baseline: `TF-IDF + LinearSVC / LogisticRegression`
  2. Recurrent sequential model: `BiLSTM` (PyTorch)
  3. Attention sequential model: Fine-tuned `DistilBERT` (Hugging Face)
- **Information Retrieval**: Multilingual `sentence-transformers` + `FAISS` for similar complaints.
- **Hybrid LLM Layer**: **Groq** API for structured priority reasoning, edge-case location extraction, and suggested actions.
- **Web App (Last Step)**: `FastAPI` backend + `React` dashboard.

## Structure
```text
citizen-complaint-nlp/
├── ml/
│   ├── data/                # raw/ and processed/ CSVs (gitignored)
│   ├── artifacts/           # saved models, tokenizers, FAISS index, metrics (gitignored)
│   ├── notebooks/           # EDA & report visualizations
│   ├── prepare_data.py      # Download/clean real NYC 311 subset & stratified split
│   ├── tokenize_analysis.py # Word vs. subword tokenization analysis
│   ├── train_baseline.py    # TF-IDF + LinearSVC / LogisticRegression
│   ├── train_bilstm.py      # PyTorch BiLSTM sequence classifier
│   ├── train_transformer.py # Fine-tuned DistilBERT sequence classifier
│   ├── evaluate.py          # Model comparison, confusion matrices, report metrics
│   ├── build_index.py       # Multilingual embeddings + FAISS index
│   ├── pipeline.py          # End-to-end hybrid analyzer (Classifier + NER + FAISS + Groq)
│   └── requirements.txt
├── backend/                 # (Step 7) FastAPI service
├── frontend/                # (Step 7) React dashboard
├── .env.example
└── .gitignore
```
# CiviTrack
