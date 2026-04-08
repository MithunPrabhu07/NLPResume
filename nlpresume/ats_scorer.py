"""
ATS Scorer — weights and scoring logic.
Each dimension is scored 0-100, then weighted into a final ATS score.
"""
from nlp_analyzer import (
    extract_skills,
    detect_sections,
    extract_experience_years,
    extract_education,
    extract_email,
    extract_phone,
    compute_similarity,
    keyword_gap_analysis,
    extract_keywords_tfidf,
    preprocess_text,
)

# ── Scoring weights (sum = 1.0) ─────────────────────────────────────────────────
WEIGHTS = {
    "keyword_match":    0.30,
    "skills_coverage":  0.25,
    "section_structure":0.15,
    "contact_info":     0.10,
    "readability":      0.10,
    "experience":       0.10,
}

# Must-have resume sections
MANDATORY_SECTIONS = {"experience", "education", "skills", "contact"}
OPTIONAL_SECTIONS  = {"summary", "projects", "certifications"}

IDEAL_WORD_COUNT = (300, 800)  # sweet spot for ATS readability


def score_keyword_match(resume_text: str, jd_text: str | None) -> tuple[float, dict]:
    """
    If JD provided: cosine similarity score.
    Without JD: score based on TF-IDF keyword density vs. general job corpus proxy.
    """
    if jd_text:
        sim = compute_similarity(
            preprocess_text(resume_text),
            preprocess_text(jd_text)
        )
        gap = keyword_gap_analysis(resume_text, jd_text)
        return min(sim, 100), {
            "similarity": sim,
            "gap": gap,
            "has_jd": True,
        }
    else:
        # Without JD, score by keyword richness
        keywords = extract_keywords_tfidf([resume_text], top_n=20)
        rich_score = min(len(keywords) * 4, 80)  # max 80 without JD
        return rich_score, {
            "top_keywords": keywords,
            "has_jd": False,
        }


def score_skills_coverage(resume_text: str, jd_text: str | None) -> tuple[float, dict]:
    resume_skills = extract_skills(resume_text)
    total_resume_skills = sum(len(v) for v in resume_skills.values())

    if jd_text:
        jd_skills = extract_skills(jd_text)
        jd_required = sum(len(v) for v in jd_skills.values())
        # How many JD skills appear in resume?
        matched = 0
        jd_flat = {s for skills in jd_skills.values() for s in skills}
        resume_flat = {s for skills in resume_skills.values() for s in skills}
        matched = len(jd_flat & resume_flat)
        score = min(matched / max(len(jd_flat), 1) * 100, 100) if jd_flat else min(total_resume_skills * 5, 90)
        return score, {
            "resume_skills": resume_skills,
            "jd_skills": jd_skills,
            "matched_skills": list(jd_flat & resume_flat),
            "missing_skills": list(jd_flat - resume_flat),
        }
    else:
        score = min(total_resume_skills * 5, 90)
        return score, {
            "resume_skills": resume_skills,
        }


def score_section_structure(resume_text: str) -> tuple[float, dict]:
    found = set(detect_sections(resume_text))
    mandatory_found = MANDATORY_SECTIONS & found
    optional_found  = OPTIONAL_SECTIONS & found

    mandatory_score = len(mandatory_found) / len(MANDATORY_SECTIONS) * 70
    optional_score  = len(optional_found) / len(OPTIONAL_SECTIONS) * 30
    score = mandatory_score + optional_score

    return round(score, 1), {
        "found_sections": sorted(found),
        "missing_mandatory": sorted(MANDATORY_SECTIONS - found),
        "optional_present": sorted(optional_found),
    }


def score_contact_info(resume_text: str) -> tuple[float, dict]:
    email   = extract_email(resume_text)
    phone   = extract_phone(resume_text)
    details = {"email": email, "phone": phone}
    score = 0
    if email != "Not found":
        score += 50
    if phone != "Not found":
        score += 50
    return float(score), details


def score_readability(resume_text: str) -> tuple[float, dict]:
    words = resume_text.split()
    wc = len(words)
    lo, hi = IDEAL_WORD_COUNT

    if lo <= wc <= hi:
        wc_score = 100
    elif wc < lo:
        wc_score = max(wc / lo * 100, 20)
    else:
        wc_score = max(100 - (wc - hi) / hi * 50, 30)

    # Penalise extremely long lines (not table-friendly)
    lines = [l for l in resume_text.splitlines() if l.strip()]
    avg_line_len = sum(len(l) for l in lines) / max(len(lines), 1)
    line_penalty = max(0, (avg_line_len - 120) / 10)
    score = max(wc_score - line_penalty, 10)

    return round(score, 1), {
        "word_count": wc,
        "ideal_range": f"{lo}–{hi} words",
        "status": "✅ Ideal" if lo <= wc <= hi else ("⚠️ Too short" if wc < lo else "⚠️ Too long"),
    }


def score_experience(resume_text: str, jd_text: str | None) -> tuple[float, dict]:
    years = extract_experience_years(resume_text)
    edu   = extract_education(resume_text)
    edu_score = min(len(edu) * 20, 40)
    exp_score = min(years * 10, 60)
    score = edu_score + exp_score
    return min(score, 100), {
        "years_detected": years,
        "education": edu,
    }


# ── Main ATS Report ─────────────────────────────────────────────────────────────

def generate_ats_report(resume_text: str, jd_text: str | None = None) -> dict:
    """
    Full ATS report. Returns scores, breakdown, and suggestions.
    """
    kw_score,  kw_details  = score_keyword_match(resume_text, jd_text)
    sk_score,  sk_details  = score_skills_coverage(resume_text, jd_text)
    sec_score, sec_details = score_section_structure(resume_text)
    ct_score,  ct_details  = score_contact_info(resume_text)
    rd_score,  rd_details  = score_readability(resume_text)
    ex_score,  ex_details  = score_experience(resume_text, jd_text)

    scores = {
        "keyword_match":    round(kw_score,  1),
        "skills_coverage":  round(sk_score,  1),
        "section_structure":round(sec_score, 1),
        "contact_info":     round(ct_score,  1),
        "readability":      round(rd_score,  1),
        "experience":       round(ex_score,  1),
    }

    overall = sum(scores[k] * WEIGHTS[k] for k in WEIGHTS)

    suggestions = build_suggestions(
        scores, sec_details, sk_details, ct_details, rd_details,
        kw_details, jd_text
    )

    return {
        "overall_score": round(overall, 1),
        "scores": scores,
        "weights": WEIGHTS,
        "kw_details":  kw_details,
        "sk_details":  sk_details,
        "sec_details": sec_details,
        "ct_details":  ct_details,
        "rd_details":  rd_details,
        "ex_details":  ex_details,
        "suggestions": suggestions,
        "has_jd":      jd_text is not None,
    }


def build_suggestions(scores, sec, sk, ct, rd, kw, jd_text) -> list[dict]:
    """Build prioritised, actionable suggestions."""
    items = []

    if ct["email"] == "Not found":
        items.append({"priority": "HIGH", "icon": "📧",
                       "text": "Add a professional email address — ATS parsers need it to identify you."})
    if ct["phone"] == "Not found":
        items.append({"priority": "HIGH", "icon": "📱",
                       "text": "Include a phone number — contact info is the first thing recruiters check."})

    if sec["missing_mandatory"]:
        missing = ", ".join(sec["missing_mandatory"]).title()
        items.append({"priority": "HIGH", "icon": "📂",
                       "text": f"Add missing sections: {missing}. These are required by most ATS systems."})

    if jd_text and kw.get("gap"):
        top_missing = kw["gap"]["missing"][:5]
        if top_missing:
            kws = ", ".join(top_missing)
            items.append({"priority": "HIGH", "icon": "🔑",
                           "text": f"Add these high-frequency JD keywords: {kws}"})

    if jd_text and sk.get("missing_skills"):
        ms = ", ".join(sk["missing_skills"][:6])
        items.append({"priority": "MEDIUM", "icon": "🛠️",
                       "text": f"JD requires skills you haven't listed: {ms}"})

    wc = rd.get("word_count", 0)
    if wc < 300:
        items.append({"priority": "MEDIUM", "icon": "📝",
                       "text": f"Resume is too short ({wc} words). Aim for 300–800 words for best ATS parsing."})
    elif wc > 800:
        items.append({"priority": "LOW", "icon": "✂️",
                       "text": f"Resume is long ({wc} words). Consider trimming to improve readability."})

    if "projects" not in sec.get("found_sections", []):
        items.append({"priority": "LOW", "icon": "💡",
                       "text": "Add a Projects section to showcase practical work and NLP/ML tools used."})

    if "certifications" not in sec.get("found_sections", []):
        items.append({"priority": "LOW", "icon": "🏆",
                       "text": "Add certifications (Coursera, AWS, Google, etc.) to strengthen your profile."})

    if scores["skills_coverage"] < 50:
        items.append({"priority": "MEDIUM", "icon": "⚡",
                       "text": "Skills section is sparse. Expand with tools, frameworks, and technologies."})

    return items
