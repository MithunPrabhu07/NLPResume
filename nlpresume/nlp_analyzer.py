import re
import nltk
import spacy
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
import numpy as np

# ── Download required NLTK data ────────────────────────────────────────────────
for pkg in ["punkt", "stopwords", "wordnet", "averaged_perceptron_tagger",
            "punkt_tab"]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

# ── Load spaCy model ────────────────────────────────────────────────────────────
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    # Cloud environments can block runtime installs; fall back to a blank model.
    nlp = spacy.blank("en")

lemmatizer = WordNetLemmatizer()
STOP_WORDS = set(stopwords.words("english"))

# ── Predefined skill taxonomy ───────────────────────────────────────────────────
TECH_SKILLS = {
    "programming": [
        "python", "java", "javascript", "typescript", "c++", "c#", "ruby",
        "go", "rust", "scala", "kotlin", "swift", "php", "r", "matlab",
        "bash", "shell", "perl", "dart", "elixir"
    ],
    "web": [
        "react", "angular", "vue", "nodejs", "node.js", "django", "flask",
        "fastapi", "spring", "express", "html", "css", "sass", "webpack",
        "next.js", "nuxt", "svelte", "tailwind", "bootstrap", "jquery"
    ],
    "data_ml": [
        "machine learning", "deep learning", "nlp", "natural language processing",
        "tensorflow", "pytorch", "keras", "scikit-learn", "pandas", "numpy",
        "matplotlib", "seaborn", "opencv", "transformers", "huggingface",
        "xgboost", "lightgbm", "spark", "hadoop", "data science",
        "computer vision", "neural network", "bert", "gpt", "llm"
    ],
    "database": [
        "sql", "mysql", "postgresql", "mongodb", "redis", "sqlite",
        "oracle", "cassandra", "elasticsearch", "dynamodb", "firebase",
        "neo4j", "influxdb"
    ],
    "cloud_devops": [
        "aws", "azure", "gcp", "docker", "kubernetes", "jenkins", "ci/cd",
        "terraform", "ansible", "git", "github", "gitlab", "linux",
        "microservices", "devops", "cloud", "heroku", "vercel"
    ],
    "soft_skills": [
        "leadership", "communication", "teamwork", "problem solving",
        "project management", "agile", "scrum", "kanban", "time management",
        "critical thinking", "collaboration", "adaptability", "creativity"
    ]
}

ALL_SKILLS = []
for category_skills in TECH_SKILLS.values():
    ALL_SKILLS.extend(category_skills)


# ── Text Preprocessing ──────────────────────────────────────────────────────────

def preprocess_text(text: str) -> str:
    """Lowercase, remove punctuation, lemmatize, remove stopwords."""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s\+\#\.]', ' ', text)
    tokens = word_tokenize(text)
    tokens = [
        lemmatizer.lemmatize(t) for t in tokens
        if t not in STOP_WORDS and len(t) > 1
    ]
    return " ".join(tokens)


def extract_keywords_tfidf(texts: list[str], top_n: int = 20) -> list[tuple]:
    """
    NLP Concept: TF-IDF keyword extraction.
    Returns top_n (word, score) tuples for the first document.
    """
    if len(texts) == 1:
        texts = texts + ["placeholder document for idf"]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=500,
        stop_words="english"
    )
    tfidf_matrix = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()
    scores = tfidf_matrix[0].toarray().flatten()

    top_indices = scores.argsort()[::-1][:top_n]
    return [(feature_names[i], round(float(scores[i]), 4)) for i in top_indices if scores[i] > 0]


def compute_similarity(text1: str, text2: str) -> float:
    """
    NLP Concept: Cosine Similarity via TF-IDF vectors.
    Returns a 0-100 similarity score.
    """
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform([text1, text2])
        score = cosine_similarity(tfidf_matrix[0], tfidf_matrix[1])[0][0]
        return round(float(score) * 100, 2)
    except Exception:
        return 0.0


# ── Named Entity Recognition ────────────────────────────────────────────────────

def extract_entities(text: str) -> dict:
    """
    NLP Concept: spaCy Named Entity Recognition (NER).
    Returns dict of entity types → list of entities.
    """
    doc = nlp(text[:5000])  # limit for speed
    entities = {}
    for ent in doc.ents:
        label = ent.label_
        if label not in entities:
            entities[label] = []
        val = ent.text.strip()
        if val and val not in entities[label]:
            entities[label].append(val)
    return entities


def extract_candidate_name(text: str) -> str:
    """Try to extract candidate name from top of resume using NER."""
    doc = nlp(text[:500])
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            return ent.text.strip()
    # Fallback: first non-empty line
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return lines[0] if lines else "Unknown"


def extract_email(text: str) -> str:
    match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', text)
    return match.group(0) if match else "Not found"


def extract_phone(text: str) -> str:
    match = re.search(
        r'(\+?\d{1,3}[\s\-]?)?(\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{4})', text
    )
    return match.group(0).strip() if match else "Not found"


def extract_linkedin(text: str) -> str:
    match = re.search(r'(linkedin\.com/in/[\w\-]+)', text, re.IGNORECASE)
    return match.group(0) if match else "Not found"


# ── Skills Extraction ───────────────────────────────────────────────────────────

def extract_skills(text: str) -> dict:
    """
    Match resume text against skill taxonomy.
    Returns dict of category → matched skills.
    """
    text_lower = text.lower()
    found = {}
    for category, skills in TECH_SKILLS.items():
        matched = []
        for skill in skills:
            # word boundary match for short skills, substring for phrases
            if len(skill) <= 3:
                pattern = r'\b' + re.escape(skill) + r'\b'
            else:
                pattern = re.escape(skill)
            if re.search(pattern, text_lower):
                matched.append(skill)
        if matched:
            found[category] = matched
    return found


def extract_education(text: str) -> list[str]:
    """Extract education-related lines."""
    degrees = ["bachelor", "master", "phd", "b.tech", "m.tech", "b.e", "m.e",
               "mba", "bsc", "msc", "b.sc", "m.sc", "doctorate", "diploma",
               "associate", "undergraduate", "postgraduate", "b.com", "m.com"]
    results = []
    for line in text.splitlines():
        line_lower = line.lower()
        if any(d in line_lower for d in degrees):
            cleaned = line.strip()
            if cleaned and len(cleaned) > 5:
                results.append(cleaned)
    return results[:5]


def extract_experience_years(text: str) -> int:
    """Heuristic: find explicit year mentions like '3 years experience'."""
    matches = re.findall(
        r'(\d+)\+?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:experience|exp)',
        text, re.IGNORECASE
    )
    if matches:
        return max(int(m) for m in matches)
    # Count unique year patterns like 2019, 2020 etc. as proxy
    years = re.findall(r'\b(20[0-2]\d|19[89]\d)\b', text)
    unique_years = sorted(set(int(y) for y in years))
    if len(unique_years) >= 2:
        return unique_years[-1] - unique_years[0]
    return 0


# ── Section Detection ───────────────────────────────────────────────────────────

SECTION_HEADERS = {
    "summary": ["summary", "objective", "about me", "profile", "overview"],
    "experience": ["experience", "work experience", "employment", "work history",
                   "professional experience", "internship"],
    "education": ["education", "academic", "qualification", "degree"],
    "skills": ["skills", "technical skills", "competencies", "technologies",
               "tools", "expertise"],
    "projects": ["projects", "project", "portfolio"],
    "certifications": ["certifications", "certificates", "achievements", "awards"],
    "contact": ["contact", "personal info", "personal details"],
}


def detect_sections(text: str) -> list[str]:
    """Return list of section names found in the resume."""
    text_lower = text.lower()
    found = []
    for section, keywords in SECTION_HEADERS.items():
        if any(kw in text_lower for kw in keywords):
            found.append(section)
    return found


# ── Keyword Gap Analysis ────────────────────────────────────────────────────────

def keyword_gap_analysis(resume_text: str, jd_text: str) -> dict:
    """
    NLP Concept: Keyword frequency comparison between resume and JD.
    Returns matched, missing, and extra keywords.
    """
    def get_ngrams(text, n=2):
        proc = preprocess_text(text)
        tokens = proc.split()
        unigrams = tokens
        bigrams = [" ".join(tokens[i:i+n]) for i in range(len(tokens)-1)]
        return set(unigrams + bigrams)

    jd_kw = get_ngrams(jd_text)
    resume_kw = get_ngrams(resume_text)

    # Filter to meaningful words (len > 3)
    jd_kw = {k for k in jd_kw if len(k) > 3}
    resume_kw = {k for k in resume_kw if len(k) > 3}

    matched = jd_kw & resume_kw
    missing = jd_kw - resume_kw

    # Rank missing by TF in JD
    jd_tokens = preprocess_text(jd_text).split()
    jd_freq = Counter(jd_tokens)

    missing_ranked = sorted(missing, key=lambda k: jd_freq.get(k, 0), reverse=True)

    return {
        "matched": sorted(matched),
        "missing": missing_ranked[:30],
        "match_count": len(matched),
        "jd_total": len(jd_kw),
        "coverage_pct": round(len(matched) / max(len(jd_kw), 1) * 100, 1)
    }
