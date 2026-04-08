"""
╔══════════════════════════════════════════════════╗
║         ResumeIQ — ATS Resume Analyzer           ║
║    NLP Mini Project  |  Built with Streamlit      ║
╚══════════════════════════════════════════════════╝
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import re
import sys
import os
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass >> & ".\.venv\Scripts\Activate.ps1"
# python -m streamlit run app.py --server.port 8503
sys.path.insert(0, os.path.dirname(__file__))

from parser import parse_resume, clean_text
from nlp_analyzer import (
    extract_candidate_name, extract_email, extract_phone,
    extract_linkedin, extract_skills, extract_education,
    extract_experience_years, extract_entities,
    extract_keywords_tfidf, preprocess_text,
    keyword_gap_analysis, compute_similarity,
)
from ats_scorer import generate_ats_report

# ── Page config ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResumeIQ — ATS Analyzer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600;700&display=swap');

/* ── Root theme ── */
:root {
    --bg:        #0a0e1a;
    --surface:   #111827;
    --surface2:  #1a2233;
    --border:    #1f2d45;
    --accent:    #00d4aa;
    --accent2:   #7c5cfc;
    --accent3:   #f59e0b;
    --danger:    #ef4444;
    --text:      #e2e8f0;
    --muted:     #64748b;
    --mono:      'Space Mono', monospace;
    --sans:      'DM Sans', sans-serif;
}

html, body, [class*="css"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--sans) !important;
}

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, #0a0e1a 0%, #111827 40%, #0d1f35 100%);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 3rem 2.5rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -80px; right: -80px;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(0,212,170,0.08) 0%, transparent 70%);
    border-radius: 50%;
}
.hero::after {
    content: '';
    position: absolute;
    bottom: -60px; left: -60px;
    width: 250px; height: 250px;
    background: radial-gradient(circle, rgba(124,92,252,0.07) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-family: var(--mono);
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    line-height: 1.2;
}
.hero-sub {
    color: var(--muted);
    font-size: 1.05rem;
    margin-top: 0.5rem;
    font-weight: 400;
}
.hero-badge {
    display: inline-block;
    background: rgba(0,212,170,0.1);
    border: 1px solid rgba(0,212,170,0.3);
    color: var(--accent);
    font-family: var(--mono);
    font-size: 0.72rem;
    padding: 0.3rem 0.8rem;
    border-radius: 20px;
    margin-top: 1rem;
    margin-right: 0.5rem;
}

/* ── Cards ── */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1.2rem;
}
.card-title {
    font-family: var(--mono);
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: var(--muted);
    margin-bottom: 0.8rem;
}
.card-value {
    font-size: 2.4rem;
    font-weight: 700;
    font-family: var(--mono);
}

/* ── Score ring label ── */
.score-ring-wrap { text-align: center; }
.score-label {
    font-size: 0.78rem;
    font-family: var(--mono);
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.3rem;
}

/* ── Pill badges ── */
.pill {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 500;
    margin: 0.2rem;
    font-family: var(--mono);
}
.pill-green  { background: rgba(0,212,170,0.12); color: var(--accent);  border: 1px solid rgba(0,212,170,0.3); }
.pill-purple { background: rgba(124,92,252,0.12); color: #a78bfa; border: 1px solid rgba(124,92,252,0.3); }
.pill-orange { background: rgba(245,158,11,0.12); color: var(--accent3); border: 1px solid rgba(245,158,11,0.3); }
.pill-red    { background: rgba(239,68,68,0.12);  color: #f87171; border: 1px solid rgba(239,68,68,0.3); }
.pill-blue   { background: rgba(59,130,246,0.12); color: #93c5fd;  border: 1px solid rgba(59,130,246,0.3); }

/* ── Suggestion cards ── */
.suggestion {
    display: flex;
    align-items: flex-start;
    gap: 0.8rem;
    padding: 0.9rem 1rem;
    border-radius: 10px;
    margin-bottom: 0.6rem;
    border-left: 3px solid;
}
.sug-HIGH   { background: rgba(239,68,68,0.07);  border-color: #ef4444; }
.sug-MEDIUM { background: rgba(245,158,11,0.07); border-color: var(--accent3); }
.sug-LOW    { background: rgba(0,212,170,0.07);  border-color: var(--accent); }
.sug-icon   { font-size: 1.2rem; }
.sug-text   { font-size: 0.9rem; line-height: 1.5; color: var(--text); }
.priority-badge {
    font-family: var(--mono);
    font-size: 0.65rem;
    padding: 0.15rem 0.5rem;
    border-radius: 4px;
    margin-left: 0.4rem;
    vertical-align: middle;
}
.p-HIGH   { background: rgba(239,68,68,0.2);  color: #f87171; }
.p-MEDIUM { background: rgba(245,158,11,0.2); color: #fbbf24; }
.p-LOW    { background: rgba(0,212,170,0.2);  color: var(--accent); }

/* ── Section header ── */
.section-header {
    font-family: var(--mono);
    font-size: 1rem;
    font-weight: 700;
    color: var(--text);
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.5rem;
    margin: 1.5rem 0 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* ── Profile strip ── */
.profile-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1.2rem;
}
.profile-item { min-width: 180px; }
.profile-label { font-size: 0.7rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.1em; font-family: var(--mono); }
.profile-value { font-size: 0.95rem; color: var(--text); margin-top: 0.2rem; word-break: break-all; }

/* ── Keyword grid ── */
.kw-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-top: 0.5rem;
}

/* ── Upload zone ── */
.stFileUploader > div {
    background: var(--surface2) !important;
    border: 2px dashed var(--border) !important;
    border-radius: 12px !important;
}

/* ── Progress-like score bar ── */
.score-row {
    margin-bottom: 0.7rem;
}
.score-row-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
    margin-bottom: 0.25rem;
    font-family: var(--mono);
    color: var(--muted);
}
.score-row-label span:last-child { color: var(--text); }
.score-bar-bg {
    background: var(--border);
    border-radius: 99px;
    height: 6px;
    overflow: hidden;
}
.score-bar-fill {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    transition: width 0.6s ease;
}

/* ── Tab overrides ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: var(--surface) !important;
    border-radius: 10px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    color: var(--muted) !important;
    font-family: var(--mono) !important;
    font-size: 0.8rem !important;
}
.stTabs [aria-selected="true"] {
    background: var(--surface2) !important;
    color: var(--accent) !important;
}
.stTabs [data-baseweb="tab-panel"] {
    background: transparent !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--accent), #00b894) !important;
    color: #0a0e1a !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: var(--mono) !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    padding: 0.6rem 1.5rem !important;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.88 !important; }

/* ── Divider ── */
hr { border-color: var(--border) !important; }

/* ── Textarea / text input ── */
.stTextArea textarea {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-family: var(--sans) !important;
    border-radius: 10px !important;
}

/* Metric cards */
[data-testid="metric-container"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
}
[data-testid="metric-container"] label {
    font-family: var(--mono) !important;
    font-size: 0.72rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
    color: var(--muted) !important;
}
[data-testid="metric-container"] [data-testid="metric-value"] {
    font-family: var(--mono) !important;
    color: var(--accent) !important;
}

/* Hide streamlit branding */
#MainMenu, footer, header { visibility: hidden; }

/* scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ── Helper functions ─────────────────────────────────────────────────────────────

def score_color(score: float) -> str:
    if score >= 80: return "#00d4aa"
    if score >= 60: return "#7c5cfc"
    if score >= 40: return "#f59e0b"
    return "#ef4444"


def score_label(score: float) -> str:
    if score >= 80: return "Excellent"
    if score >= 65: return "Good"
    if score >= 50: return "Fair"
    if score >= 35: return "Needs Work"
    return "Poor"


def gauge_chart(score: float, title: str = "ATS Score", height: int = 280):
    color = score_color(score)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": title, "font": {"family": "Space Mono", "size": 13, "color": "#64748b"}},
        number={"font": {"family": "Space Mono", "size": 42, "color": color}, "suffix": "%"},
        gauge={
            "axis": {"range": [0, 100], "tickfont": {"color": "#64748b", "size": 10}},
            "bar": {"color": color, "thickness": 0.25},
            "bgcolor": "#1a2233",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 35],  "color": "rgba(239,68,68,0.08)"},
                {"range": [35, 60], "color": "rgba(245,158,11,0.08)"},
                {"range": [60, 80], "color": "rgba(124,92,252,0.08)"},
                {"range": [80, 100],"color": "rgba(0,212,170,0.08)"},
            ],
            "threshold": {
                "line": {"color": color, "width": 3},
                "thickness": 0.8,
                "value": score,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        margin=dict(t=40, b=10, l=30, r=30),
        height=height,
    )
    return fig


def radar_chart(scores: dict) -> go.Figure:
    labels = {
        "keyword_match": "Keywords",
        "skills_coverage": "Skills",
        "section_structure": "Structure",
        "contact_info": "Contact",
        "readability": "Readability",
        "experience": "Experience",
    }
    cats = list(labels.values())
    vals = [scores.get(k, 0) for k in labels]
    vals += vals[:1]
    cats += cats[:1]

    fig = go.Figure(go.Scatterpolar(
        r=vals, theta=cats,
        fill='toself',
        fillcolor='rgba(0,212,170,0.08)',
        line=dict(color='#00d4aa', width=2),
        marker=dict(color='#00d4aa', size=7),
    ))
    fig.update_layout(
        polar=dict(
            bgcolor='rgba(0,0,0,0)',
            radialaxis=dict(
                range=[0, 100], visible=True,
                gridcolor='#1f2d45', tickcolor='#64748b',
                tickfont=dict(color='#64748b', size=9),
                color='#64748b',
            ),
            angularaxis=dict(gridcolor='#1f2d45', tickcolor='#64748b',
                             tickfont=dict(color='#e2e8f0', size=11)),
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        margin=dict(t=30, b=30, l=40, r=40),
        height=320,
    )
    return fig


def bar_chart_scores(scores: dict) -> go.Figure:
    labels = {
        "keyword_match": "Keyword Match",
        "skills_coverage": "Skills Coverage",
        "section_structure": "Section Structure",
        "contact_info": "Contact Info",
        "readability": "Readability",
        "experience": "Experience",
    }
    names  = [labels[k] for k in scores]
    values = list(scores.values())
    colors = [score_color(v) for v in values]

    fig = go.Figure(go.Bar(
        x=values, y=names,
        orientation='h',
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:.0f}%" for v in values],
        textposition='outside',
        textfont=dict(family='Space Mono', size=11, color='#e2e8f0'),
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(range=[0, 115], gridcolor='#1f2d45', tickfont=dict(color='#64748b')),
        yaxis=dict(gridcolor='#1f2d45', tickfont=dict(color='#e2e8f0', size=12)),
        margin=dict(t=10, b=10, l=10, r=60),
        height=280,
    )
    return fig


def skill_pie(resume_skills: dict) -> go.Figure:
    labels, values = [], []
    cat_labels = {
        "programming": "Programming", "web": "Web/Frontend",
        "data_ml": "Data & ML", "database": "Databases",
        "cloud_devops": "Cloud/DevOps", "soft_skills": "Soft Skills",
    }
    for cat, skills in resume_skills.items():
        if skills:
            labels.append(cat_labels.get(cat, cat))
            values.append(len(skills))
    if not labels:
        return None
    colors = ['#00d4aa','#7c5cfc','#f59e0b','#3b82f6','#ec4899','#10b981']
    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        marker=dict(colors=colors[:len(labels)], line=dict(color='#0a0e1a', width=2)),
        hole=0.5,
        textfont=dict(family='Space Mono', size=11),
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        showlegend=True,
        legend=dict(font=dict(color='#e2e8f0', size=11)),
        margin=dict(t=10, b=10, l=10, r=10),
        height=280,
    )
    return fig


def pills_html(items: list, pill_class: str = "pill-green") -> str:
    if not items:
        return "<span style='color:#64748b;font-size:0.85rem'>None detected</span>"
    return "".join(f'<span class="pill {pill_class}">{i}</span>' for i in items)


def score_bar_html(label: str, value: float, weight: float) -> str:
    pct = f"{value:.0f}%"
    return f"""
<div class="score-row">
  <div class="score-row-label">
    <span>{label} <span style='color:#1f2d45;font-size:0.7rem'>({int(weight*100)}% weight)</span></span>
    <span>{pct}</span>
  </div>
  <div class="score-bar-bg">
    <div class="score-bar-fill" style="width:{value}%;background:linear-gradient(90deg,{score_color(value)},{score_color(value)}88)"></div>
  </div>
</div>"""


# ── Session State Init ────────────────────────────────────────────────────────────
if "report" not in st.session_state:
    st.session_state["report"] = None
if "resume_text" not in st.session_state:
    st.session_state["resume_text"] = ""
if "jd_text" not in st.session_state:
    st.session_state["jd_text"] = ""


# ── HERO ─────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <p class="hero-title">🧠 ResumeIQ</p>
    <p class="hero-sub">AI-powered ATS Resume Analyzer — NLP-driven insights to land your next role</p>
    <span class="hero-badge">TF-IDF</span>
    <span class="hero-badge">Cosine Similarity</span>
    <span class="hero-badge">Named Entity Recognition</span>
    <span class="hero-badge">Keyword Gap Analysis</span>
    <span class="hero-badge">spaCy · NLTK · scikit-learn</span>
</div>
""", unsafe_allow_html=True)

# ── Upload section ────────────────────────────────────────────────────────────────
col_upload, col_jd = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown("### 📄 Upload Resume")
    st.caption("Supports PDF, DOCX, and TXT formats")
    resume_file = st.file_uploader(
        "Drop your resume here", type=["pdf", "docx", "txt"],
        label_visibility="collapsed", key="resume_uploader"
    )

with col_jd:
    st.markdown("### 💼 Job Description *(optional)*")
    st.caption("Paste JD or upload a file for targeted analysis")
    jd_tab1, jd_tab2 = st.tabs(["✏️ Paste JD", "📁 Upload JD file"])
    with jd_tab1:
        jd_paste = st.text_area(
            "Paste the Job Description here",
            height=140, placeholder="Paste the full job description here...",
            label_visibility="collapsed"
        )
    with jd_tab2:
        jd_file = st.file_uploader(
            "Upload JD", type=["pdf", "docx", "txt"],
            label_visibility="collapsed", key="jd_uploader"
        )

# ── Analyse button ────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
_, btn_col, _ = st.columns([2, 1, 2])
with btn_col:
    analyse_btn = st.button("🚀  Analyse Resume", use_container_width=True)

if analyse_btn:
    if not resume_file:
        st.error("Please upload a resume file to continue.")
    else:
        with st.spinner("Parsing resume & running NLP pipeline…"):
            try:
                resume_raw  = parse_resume(resume_file)
                resume_text = clean_text(resume_raw)

                jd_text = None
                if jd_paste and jd_paste.strip():
                    jd_text = clean_text(jd_paste)
                elif jd_file:
                    jd_raw  = parse_resume(jd_file)
                    jd_text = clean_text(jd_raw)

                report = generate_ats_report(resume_text, jd_text)
                st.session_state["report"]      = report
                st.session_state["resume_text"] = resume_text
                st.session_state["jd_text"]     = jd_text or ""
            except Exception as e:
                st.error(f"Error processing file: {e}")

# ── Results ───────────────────────────────────────────────────────────────────────
report = st.session_state.get("report")
resume_text = st.session_state.get("resume_text", "")
jd_text     = st.session_state.get("jd_text", "")

if report:
    st.markdown("---")
    st.markdown("## 📊 Analysis Results")

    overall = report["overall_score"]
    scores  = report["scores"]

    # ── Top row: gauge + overview ─────────────────────────────────────────────
    g_col, info_col = st.columns([1, 2], gap="large")

    with g_col:
        st.plotly_chart(
            gauge_chart(overall, f"Overall ATS Score\n{score_label(overall)}"),
            use_container_width=True, config={"displayModeBar": False}
        )

    with info_col:
        name    = extract_candidate_name(resume_text)
        email   = extract_email(resume_text)
        phone   = extract_phone(resume_text)
        linkedin= extract_linkedin(resume_text)
        exp_yrs = extract_experience_years(resume_text)
        edu     = extract_education(resume_text)

        st.markdown(f"""
        <div class="profile-strip">
            <div class="profile-item">
                <div class="profile-label">Candidate</div>
                <div class="profile-value">👤 {name}</div>
            </div>
            <div class="profile-item">
                <div class="profile-label">Email</div>
                <div class="profile-value">📧 {email}</div>
            </div>
            <div class="profile-item">
                <div class="profile-label">Phone</div>
                <div class="profile-value">📱 {phone}</div>
            </div>
            <div class="profile-item">
                <div class="profile-label">LinkedIn</div>
                <div class="profile-value">🔗 {linkedin}</div>
            </div>
            <div class="profile-item">
                <div class="profile-label">Exp. Years</div>
                <div class="profile-value">🗓️ {exp_yrs}+ yrs</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if edu:
            st.markdown(f"""
            <div class="card">
                <div class="card-title">🎓 Education Detected</div>
                {''.join(f"<div style='font-size:0.88rem;color:#e2e8f0;margin-bottom:0.3rem'>• {e}</div>" for e in edu)}
            </div>
            """, unsafe_allow_html=True)

        # Score bars
        st.markdown("""<div class="card-title" style="margin-top:0.8rem">Score Breakdown</div>""", unsafe_allow_html=True)
        bar_labels = {
            "keyword_match": "Keyword Match",
            "skills_coverage": "Skills Coverage",
            "section_structure": "Section Structure",
            "contact_info": "Contact Info",
            "readability": "Readability",
            "experience": "Experience",
        }
        bars_html = "".join(
            score_bar_html(bar_labels[k], v, report["weights"][k])
            for k, v in scores.items()
        )
        st.markdown(bars_html, unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tabs = st.tabs([
        "📈 Visual Analytics",
        "🛠️ Skills Deep-Dive",
        "🔑 Keywords & NLP",
        "💼 JD Comparison" if jd_text else "💼 JD Comparison (no JD)",
        "💡 Suggestions",
    ])

    # ── Tab 1: Visual Analytics ───────────────────────────────────────────────
    with tabs[0]:
        r_col, b_col = st.columns(2, gap="large")
        with r_col:
            st.markdown("#### 🕸️ Radar Chart — Dimension Scores")
            st.plotly_chart(radar_chart(scores), use_container_width=True,
                            config={"displayModeBar": False})
        with b_col:
            st.markdown("#### 📊 Score Bar Chart")
            st.plotly_chart(bar_chart_scores(scores), use_container_width=True,
                            config={"displayModeBar": False})

        # Sections found
        sec = report["sec_details"]
        st.markdown("#### 📂 Resume Sections Detected")
        found_html   = pills_html(sec.get("found_sections", []),    "pill-green")
        missing_html = pills_html(sec.get("missing_mandatory", []), "pill-red")
        optional_html= pills_html(sec.get("optional_present", []),  "pill-purple")
        st.markdown(f"""
        <div class="card">
            <div style='margin-bottom:0.6rem'>
                <span class="card-title">✅ Found</span><br>{found_html}
            </div>
            <div style='margin-bottom:0.6rem'>
                <span class="card-title">❌ Missing (mandatory)</span><br>{missing_html}
            </div>
            <div>
                <span class="card-title">⭐ Optional Sections Present</span><br>{optional_html}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Readability
        rd = report["rd_details"]
        rc1, rc2, rc3 = st.columns(3)
        rc1.metric("Word Count", rd["word_count"])
        rc2.metric("Ideal Range", rd["ideal_range"])
        rc3.metric("Status", rd["status"])

    # ── Tab 2: Skills ─────────────────────────────────────────────────────────
    with tabs[1]:
        sk = report["sk_details"]
        resume_skills = sk.get("resume_skills", {})

        cat_labels = {
            "programming": "💻 Programming",
            "web":         "🌐 Web / Frontend",
            "data_ml":     "🤖 Data & ML",
            "database":    "🗄️ Databases",
            "cloud_devops":"☁️ Cloud / DevOps",
            "soft_skills": "🤝 Soft Skills",
        }
        pill_colors = {
            "programming": "pill-green",
            "web":         "pill-blue",
            "data_ml":     "pill-purple",
            "database":    "pill-orange",
            "cloud_devops":"pill-blue",
            "soft_skills": "pill-orange",
        }

        sk_pie = skill_pie(resume_skills)
        sk_col1, sk_col2 = st.columns([1, 1], gap="large")
        with sk_col1:
            if sk_pie:
                st.markdown("#### 🥧 Skills Distribution")
                st.plotly_chart(sk_pie, use_container_width=True, config={"displayModeBar": False})
        with sk_col2:
            total = sum(len(v) for v in resume_skills.values())
            st.metric("Total Skills Detected", total)
            if sk.get("matched_skills"):
                st.markdown(f"**✅ Skills matched to JD:** {len(sk['matched_skills'])}")
            if sk.get("missing_skills"):
                st.markdown(f"**❌ Skills missing from JD:** {len(sk['missing_skills'])}")

        st.markdown("---")
        for cat, skills in resume_skills.items():
            if skills:
                pills = pills_html([s.title() for s in skills], pill_colors.get(cat, "pill-green"))
                st.markdown(f"""
                <div class="card">
                    <div class="card-title">{cat_labels.get(cat, cat)}</div>
                    <div class="kw-grid">{pills}</div>
                </div>
                """, unsafe_allow_html=True)

        if sk.get("missing_skills"):
            st.markdown("#### ❌ Skills in JD that are missing from your resume")
            miss_pills = pills_html([s.title() for s in sk["missing_skills"]], "pill-red")
            st.markdown(f'<div class="card"><div class="kw-grid">{miss_pills}</div></div>',
                        unsafe_allow_html=True)

    # ── Tab 3: Keywords & NLP ─────────────────────────────────────────────────
    with tabs[2]:
        st.markdown("""
        <div class="card">
            <div class="card-title">🔬 NLP Concepts Used in This Analysis</div>
            <div style="font-size:0.88rem;line-height:1.8;color:#94a3b8">
            <b style="color:#00d4aa">TF-IDF (Term Frequency–Inverse Document Frequency)</b> — Scores how important
            a word is to your resume relative to a general corpus. Used for keyword extraction and JD comparison.<br>
            <b style="color:#7c5cfc">Cosine Similarity</b> — Measures the angle between TF-IDF vector representations of your
            resume and the JD. A score of 100% means identical. Used for the JD match score.<br>
            <b style="color:#f59e0b">Named Entity Recognition (NER)</b> — spaCy's en_core_web_sm model identifies
            PERSON, ORG, GPE, and DATE entities to extract your name, companies, and education.<br>
            <b style="color:#3b82f6">Lemmatisation + Stopword Removal</b> — NLTK-based preprocessing to normalise
            words (running → run) and remove noise before vectorisation.<br>
            <b style="color:#ec4899">Keyword Gap Analysis</b> — N-gram overlap between resume and JD to identify
            high-frequency JD terms missing from your resume.
            </div>
        </div>
        """, unsafe_allow_html=True)

        # TF-IDF keywords
        kw = report["kw_details"]
        if not kw.get("has_jd"):
            kw_list = kw.get("top_keywords", [])
        else:
            kw_list = extract_keywords_tfidf([preprocess_text(resume_text)], top_n=25)

        if kw_list:
            st.markdown("#### 🔑 Top TF-IDF Keywords from Your Resume")
            kw_df = pd.DataFrame(kw_list, columns=["Keyword", "TF-IDF Score"])
            fig_kw = px.bar(
                kw_df.head(20), x="TF-IDF Score", y="Keyword",
                orientation="h",
                color="TF-IDF Score",
                color_continuous_scale=["#1a2233", "#7c5cfc", "#00d4aa"],
            )
            fig_kw.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                coloraxis_showscale=False,
                yaxis=dict(tickfont=dict(color="#e2e8f0", size=11), gridcolor="#1f2d45"),
                xaxis=dict(tickfont=dict(color="#64748b"), gridcolor="#1f2d45"),
                margin=dict(t=10, b=10, l=10, r=10),
                height=380,
            )
            fig_kw.update_traces(marker_line_width=0)
            st.plotly_chart(fig_kw, use_container_width=True, config={"displayModeBar": False})

        # NER entities
        st.markdown("#### 🏷️ Named Entities Detected (spaCy NER)")
        entities = extract_entities(resume_text)
        ent_map = {
            "PERSON": ("👤 People", "pill-green"),
            "ORG":    ("🏢 Organisations", "pill-purple"),
            "GPE":    ("📍 Locations", "pill-blue"),
            "DATE":   ("📅 Dates", "pill-orange"),
            "PRODUCT":("📦 Products", "pill-green"),
        }
        ent_html = ""
        for label, (display, color) in ent_map.items():
            ents = entities.get(label, [])
            if ents:
                pills = pills_html(ents[:10], color)
                ent_html += f"""
                <div style='margin-bottom:0.8rem'>
                    <div class='card-title'>{display}</div>
                    <div class='kw-grid'>{pills}</div>
                </div>"""
        if ent_html:
            st.markdown(f'<div class="card">{ent_html}</div>', unsafe_allow_html=True)
        else:
            st.info("No named entities detected.")

    # ── Tab 4: JD Comparison ─────────────────────────────────────────────────
    with tabs[3]:
        if not jd_text:
            st.info("Upload or paste a Job Description above to unlock JD comparison features.")
            st.markdown("""
            <div class="card">
                <div class="card-title">What you'll get with a JD</div>
                <ul style="color:#94a3b8;font-size:0.9rem;line-height:2">
                    <li>Cosine Similarity score between your resume and the JD</li>
                    <li>Matched vs. missing keywords ranked by JD frequency</li>
                    <li>Skill gap table — which JD skills you have/lack</li>
                    <li>Targeted suggestions to improve your match rate</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        else:
            sim_score = compute_similarity(
                preprocess_text(resume_text), preprocess_text(jd_text)
            )
            gap = keyword_gap_analysis(resume_text, jd_text)

            sim_col, cov_col, match_col = st.columns(3)
            sim_col.metric("🎯 Cosine Similarity", f"{sim_score:.1f}%")
            cov_col.metric("📊 Keyword Coverage", f"{gap['coverage_pct']}%")
            match_col.metric("✅ Matched Keywords", gap['match_count'])

            st.plotly_chart(
                gauge_chart(sim_score, "JD Match Score", height=250),
                use_container_width=True, config={"displayModeBar": False}
            )

            jd_col1, jd_col2 = st.columns(2, gap="large")
            with jd_col1:
                st.markdown("#### ✅ Matched Keywords")
                matched_pills = pills_html(sorted(gap["matched"])[:40], "pill-green")
                st.markdown(f'<div class="card"><div class="kw-grid">{matched_pills}</div></div>',
                            unsafe_allow_html=True)
            with jd_col2:
                st.markdown("#### ❌ Missing Keywords (ranked by JD frequency)")
                missing_pills = pills_html(gap["missing"][:30], "pill-red")
                st.markdown(f'<div class="card"><div class="kw-grid">{missing_pills}</div></div>',
                            unsafe_allow_html=True)

            # JD skill comparison table
            sk = report["sk_details"]
            if sk.get("jd_skills") and sk.get("resume_skills"):
                st.markdown("#### 🛠️ Skills Comparison Table")
                jd_flat     = {s for skills in sk["jd_skills"].values()    for s in skills}
                resume_flat = {s for skills in sk["resume_skills"].values() for s in skills}
                all_jd_skills = sorted(jd_flat)
                table_rows = []
                for skill in all_jd_skills:
                    table_rows.append({
                        "Skill": skill.title(),
                        "In Resume": "✅" if skill in resume_flat else "❌",
                        "In JD": "✅",
                    })
                if table_rows:
                    df = pd.DataFrame(table_rows)
                    st.dataframe(
                        df, use_container_width=True, hide_index=True,
                        column_config={
                            "Skill":     st.column_config.TextColumn("Skill"),
                            "In Resume": st.column_config.TextColumn("In Resume"),
                            "In JD":     st.column_config.TextColumn("In JD"),
                        }
                    )

    # ── Tab 5: Suggestions ───────────────────────────────────────────────────
    with tabs[4]:
        suggestions = report.get("suggestions", [])
        if not suggestions:
            st.success("🎉 Your resume looks great! No major issues detected.")
        else:
            high   = [s for s in suggestions if s["priority"] == "HIGH"]
            medium = [s for s in suggestions if s["priority"] == "MEDIUM"]
            low    = [s for s in suggestions if s["priority"] == "LOW"]

            if high:
                st.markdown("### 🔴 High Priority")
                for s in high:
                    st.markdown(f"""
                    <div class="suggestion sug-HIGH">
                        <span class="sug-icon">{s['icon']}</span>
                        <span class="sug-text">{s['text']}
                            <span class="priority-badge p-HIGH">HIGH</span>
                        </span>
                    </div>""", unsafe_allow_html=True)

            if medium:
                st.markdown("### 🟡 Medium Priority")
                for s in medium:
                    st.markdown(f"""
                    <div class="suggestion sug-MEDIUM">
                        <span class="sug-icon">{s['icon']}</span>
                        <span class="sug-text">{s['text']}
                            <span class="priority-badge p-MEDIUM">MEDIUM</span>
                        </span>
                    </div>""", unsafe_allow_html=True)

            if low:
                st.markdown("### 🟢 Low Priority / Nice to Have")
                for s in low:
                    st.markdown(f"""
                    <div class="suggestion sug-LOW">
                        <span class="sug-icon">{s['icon']}</span>
                        <span class="sug-text">{s['text']}
                            <span class="priority-badge p-LOW">LOW</span>
                        </span>
                    </div>""", unsafe_allow_html=True)

        # Score improvement tips
        st.markdown("---")
        st.markdown("#### 📚 How ATS Scoring Works")
        weights_data = {
            "Dimension": ["Keyword Match", "Skills Coverage", "Section Structure",
                          "Contact Info", "Readability", "Experience"],
            "Weight": ["30%", "25%", "15%", "10%", "10%", "10%"],
            "NLP Method": [
                "TF-IDF + Cosine Similarity",
                "Skill taxonomy matching",
                "Section header detection",
                "Regex extraction",
                "Word count heuristic",
                "Year pattern extraction",
            ]
        }
        st.dataframe(pd.DataFrame(weights_data), use_container_width=True, hide_index=True)

# ── Footer ────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center;color:#1f2d45;font-family:Space Mono,monospace;font-size:0.72rem;padding:1rem 0'>
    ResumeIQ · NLP Mini Project · Built with Streamlit, spaCy, NLTK, scikit-learn
</div>
""", unsafe_allow_html=True)
