# 🧠 ResumeIQ — ATS Resume Analyzer

An NLP-powered ATS resume analyzer built with Streamlit.  
Upload your resume (PDF / DOCX / TXT) and get instant ATS scoring, keyword analysis, skill gap detection, and JD matching.

---

## 📁 Project Structure

```
resume_ats_parser/
├── app.py                  ← Main Streamlit application
├── requirements.txt        ← All Python dependencies
├── README.md               ← This file
└── utils/
    ├── __init__.py
    ├── parser.py           ← File parsing (PDF, DOCX, TXT)
    ├── nlp_analyzer.py     ← TF-IDF, NER, cosine similarity, keyword extraction
    └── ats_scorer.py       ← ATS scoring engine (weighted multi-dimension)
```

---

## ⚙️ Setup & Run

### 1. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```
> **Note:** The `requirements.txt` includes the spaCy English model via a direct URL.  
> If it fails, run this separately:
> ```bash
> python -m spacy download en_core_web_sm
> ```

### 3. Run the app
```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## 🔬 NLP Concepts Used

| Concept | Library | Purpose |
|---|---|---|
| TF-IDF | scikit-learn | Keyword extraction & importance scoring |
| Cosine Similarity | scikit-learn | Resume ↔ JD match score |
| Named Entity Recognition | spaCy | Extract names, orgs, dates |
| Lemmatisation | NLTK (WordNet) | Normalise words before vectorisation |
| Stopword Removal | NLTK | Remove noise tokens |
| N-gram Keyword Gap | Custom | Find missing JD keywords in resume |
| Skill Taxonomy Matching | Regex | Categorise skills into domains |

---

## ✨ Features

- 📄 **Multi-format parsing** — PDF, DOCX, TXT
- 🎯 **ATS Score** — Weighted across 6 NLP dimensions
- 💼 **JD Comparison** — Cosine similarity + keyword gap analysis
- 🛠️ **Skills Deep-Dive** — Category-wise skill extraction
- 🏷️ **NER** — Name, email, phone, org detection
- 📊 **Visual Analytics** — Radar, gauge, bar charts (Plotly)
- 💡 **Prioritised Suggestions** — HIGH / MEDIUM / LOW fixes
- 🌙 **Dark UI** — Custom Streamlit theme

---

## 🐛 Troubleshooting

| Error | Fix |
|---|---|
| `spacy.errors.IOError` | Run `python -m spacy download en_core_web_sm` |
| `ModuleNotFoundError: pdfplumber` | Run `pip install -r requirements.txt` |
| `NLTK punkt not found` | The app auto-downloads on first run |
| Port already in use | Run `streamlit run app.py --server.port 8502` |
