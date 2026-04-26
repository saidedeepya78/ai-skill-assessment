# =============================================================================
# AI Skill Assessment System — Extended Edition
# Features: PDF Upload, Radar Chart, Adaptive Questioning, Hiring Recommendation,
#           Fuzzy Skill Matching, Candidate Profile, PDF Export, Self vs AI Score,
#           Mode Toggle, Session JSON Export, Time-Boxed Interview
# =============================================================================
#
# SETUP:
#   pip install streamlit groq python-dotenv pdfplumber reportlab matplotlib
#   Add GROQ_API_KEY to .env or export as environment variable
#   Run: streamlit run app.py
# =============================================================================

import os
import re
import ast
import json
import time
import math
import io
import datetime
import difflib
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pdfplumber
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
GROQ_MODEL = "llama-3.3-70b-versatile"


# =============================================================================
# Groq Client
# =============================================================================

def get_groq_client() -> Groq:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to your .env file or export it. "
            "Get a free key at https://console.groq.com/keys"
        )
    return Groq(api_key=api_key)


# =============================================================================
# FEATURE 1 — PDF Resume Upload
# =============================================================================

def extract_text_from_pdf(uploaded_file) -> str:
    """Extract plain text from an uploaded PDF file using pdfplumber."""
    try:
        with pdfplumber.open(uploaded_file) as pdf:
            pages_text = []
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages_text.append(text)
        return "\n".join(pages_text)
    except Exception as e:
        raise RuntimeError(f"Failed to extract text from PDF: {e}")


# =============================================================================
# FEATURE 5 — Fuzzy Skill Matching (using difflib, drop-in for rapidfuzz)
# =============================================================================

def fuzzy_match(skill_a: str, skill_b: str, threshold: float = 0.72) -> bool:
    """
    Returns True if skill_a and skill_b are similar enough.
    Uses difflib.SequenceMatcher (stdlib alternative to rapidfuzz).
    threshold: 0.0 - 1.0, higher = stricter match.
    """
    ratio = difflib.SequenceMatcher(
        None, skill_a.lower().strip(), skill_b.lower().strip()
    ).ratio()
    return ratio >= threshold


def match_skills(jd_skills: list, resume_skills: list) -> dict:
    """
    Compares JD skills against Resume skills using fuzzy matching.
    Improved over original: uses fuzzy_match for better accuracy.
    """
    jd_lower    = {s.lower(): s for s in jd_skills}
    res_lower   = {s.lower(): s for s in resume_skills}

    matched_jd_keys  = set()
    matched_res_keys = set()

    # First pass: exact match
    for jk in jd_lower:
        if jk in res_lower:
            matched_jd_keys.add(jk)
            matched_res_keys.add(jk)

    # Second pass: fuzzy match for remaining
    remaining_jd  = set(jd_lower.keys())  - matched_jd_keys
    remaining_res = set(res_lower.keys()) - matched_res_keys

    for jk in remaining_jd:
        for rk in remaining_res:
            if fuzzy_match(jk, rk):
                matched_jd_keys.add(jk)
                matched_res_keys.add(rk)
                break

    missing_keys = set(jd_lower.keys())  - matched_jd_keys
    extra_keys   = set(res_lower.keys()) - matched_res_keys

    return {
        "matched_skills": sorted([jd_lower[k] for k in matched_jd_keys]),
        "missing_skills": sorted([jd_lower[k] for k in missing_keys]),
        "extra_skills":   sorted([res_lower[k] for k in extra_keys]),
    }


# =============================================================================
# FEATURE 3 — Adaptive Questioning Logic
# =============================================================================

def get_next_level(current_score: int, current_level: str) -> str:
    """
    Determines the next question level based on the score received.
      score >= 7  → move to harder level
      score 4–6  → move forward (same advancement, standard flow)
      score < 4  → repeat same level
    Returns: "easy" | "medium" | "hard"
    """
    levels = ["easy", "medium", "hard"]
    idx = levels.index(current_level) if current_level in levels else 0

    if current_score >= 7:
        next_idx = min(idx + 1, len(levels) - 1)
    elif current_score >= 4:
        next_idx = min(idx + 1, len(levels) - 1)
    else:
        next_idx = idx  # repeat same level

    return levels[next_idx]


# =============================================================================
# Core LLM Functions (Preserved)
# =============================================================================

def extract_skills(text: str) -> list:
    client = get_groq_client()
    prompt = f"""Extract all technical skills from the following text.
Return ONLY a valid Python list of strings — no explanation, no markdown, no code fences.
Example output format: ["Python", "FastAPI", "PostgreSQL", "Docker"]

Text:
{text}
"""
    response = client.chat.completions.create(
        model=GROQ_MODEL, max_tokens=512,
        messages=[{"role": "user", "content": prompt}]
    )
    raw = response.choices[0].message.content.strip()
    return parse_skills_response(raw)


def parse_skills_response(raw: str) -> list:
    cleaned = re.sub(r"```(?:python)?", "", raw).replace("```", "").strip()
    try:
        parsed = ast.literal_eval(cleaned)
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except (ValueError, SyntaxError):
        pass
    fallback = [s.strip().strip('"').strip("'") for s in re.split(r"[,\n]", cleaned) if s.strip()]
    return [item for item in fallback if item and item not in ("[]", "[", "]")]


def generate_questions(skill: str) -> dict:
    client = get_groq_client()
    prompt = f"""Generate 3 interview questions for the technical skill: {skill}

Rules:
- easy:   A beginner-level conceptual or definition question.
- medium: A practical, scenario-based question requiring hands-on knowledge.
- hard:   An advanced question involving architecture, tradeoffs, or debugging.

Return ONLY valid JSON — no explanation, no markdown, no code fences.
Exact format:
{{
  "easy": "question text here",
  "medium": "question text here",
  "hard": "question text here"
}}"""
    response = client.chat.completions.create(
        model=GROQ_MODEL, max_tokens=512,
        messages=[{"role": "user", "content": prompt}]
    )
    raw     = response.choices[0].message.content.strip()
    cleaned = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
    for parser in (ast.literal_eval, json.loads):
        try:
            parsed = parser(cleaned)
            if all(k in parsed for k in ("easy", "medium", "hard")):
                return {k: str(parsed[k]).strip() for k in ("easy", "medium", "hard")}
        except (ValueError, SyntaxError, json.JSONDecodeError, KeyError):
            pass
    return {
        "easy":   f"What is {skill} and when would you use it?",
        "medium": f"Describe a real project where you used {skill} to solve a problem.",
        "hard":   f"What are the key tradeoffs when scaling {skill} in a production environment?",
    }


def evaluate_answer(skill: str, question: str, answer: str) -> dict:
    client = get_groq_client()
    prompt = f"""You are a strict but fair technical interviewer evaluating a candidate's answer.

Skill being assessed : {skill}
Question asked       : {question}
Candidate's answer   : {answer}

Evaluate the answer and return ONLY valid JSON — no explanation, no markdown, no code fences.
Exact format:
{{
  "score": <integer 0-10>,
  "level": "<Beginner | Intermediate | Advanced>",
  "feedback": "<2-3 sentence constructive feedback>"
}}

Scoring guide:
  0-3  → Incorrect or very vague — Beginner
  4-6  → Partially correct, missing depth — Intermediate
  7-10 → Accurate, detailed, practical — Advanced"""
    response = client.chat.completions.create(
        model=GROQ_MODEL, max_tokens=300,
        messages=[{"role": "user", "content": prompt}]
    )
    raw     = response.choices[0].message.content.strip()
    cleaned = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
    for parser in (ast.literal_eval, json.loads):
        try:
            parsed = parser(cleaned)
            if all(k in parsed for k in ("score", "level", "feedback")):
                return {
                    "score":    max(0, min(10, int(parsed["score"]))),
                    "level":    str(parsed["level"]).strip(),
                    "feedback": str(parsed["feedback"]).strip(),
                }
        except (ValueError, SyntaxError, json.JSONDecodeError, KeyError):
            pass
    return {"score": 5, "level": "Intermediate", "feedback": "Answer received."}


def analyze_gaps(jd_skills: list, evaluation_results: dict) -> dict:
    missing_skills  = []
    weak_skills     = []
    moderate_skills = []
    strong_skills   = []
    assessed_lower  = {s.lower(): s for s in evaluation_results}

    for skill in jd_skills:
        key = skill.lower()
        if key not in assessed_lower:
            missing_skills.append(skill)
            continue
        evals = evaluation_results[assessed_lower[key]]
        if not evals:
            missing_skills.append(skill)
            continue
        scores    = [e["score"] for e in evals]
        avg_score = round(sum(scores) / len(scores), 1)
        entry = {"skill": skill, "avg_score": avg_score,
                 "level": evals[-1].get("level", "N/A")}
        if avg_score <= 3:
            weak_skills.append(entry)
        elif avg_score <= 7:
            moderate_skills.append(entry)
        else:
            strong_skills.append(entry)

    return {
        "missing_skills":  missing_skills,
        "weak_skills":     sorted(weak_skills,     key=lambda x: x["avg_score"]),
        "moderate_skills": sorted(moderate_skills, key=lambda x: x["avg_score"]),
        "strong_skills":   sorted(strong_skills,   key=lambda x: x["avg_score"], reverse=True),
    }


def generate_learning_plan(skill: str, current_level: str) -> dict:
    level_map = {
        "missing":      ("Beginner",     "Intermediate"),
        "beginner":     ("Beginner",     "Intermediate"),
        "intermediate": ("Intermediate", "Advanced"),
        "advanced":     ("Advanced",     "Expert"),
    }
    from_lvl, to_lvl = level_map.get(current_level.lower(), ("Beginner", "Intermediate"))
    client = get_groq_client()
    prompt = f"""You are an expert technical coach. Create a structured, actionable learning plan.

Skill          : {skill}
Current level  : {from_lvl}
Target level   : {to_lvl}

Return ONLY valid JSON — no explanation, no markdown, no code fences.
Exact format:
{{
  "target_level"  : "{to_lvl}",
  "time_estimate" : "<e.g. 3-4 weeks, 2-3 months>",
  "topics"        : ["topic 1", "topic 2", "topic 3", "topic 4", "topic 5"],
  "resources"     : [
    {{"title": "Resource name", "url": "https://...", "type": "Free/Paid/Book/Course/Docs"}},
    {{"title": "Resource name", "url": "https://...", "type": "Free/Paid/Book/Course/Docs"}},
    {{"title": "Resource name", "url": "https://...", "type": "Free/Paid/Book/Course/Docs"}}
  ],
  "action_plan"   : [
    "Week 1: ...",
    "Week 2: ...",
    "Week 3: ...",
    "Week 4: ..."
  ]
}}"""
    response = client.chat.completions.create(
        model=GROQ_MODEL, max_tokens=800,
        messages=[{"role": "user", "content": prompt}]
    )
    raw     = response.choices[0].message.content.strip()
    cleaned = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
    for parser in (ast.literal_eval, json.loads):
        try:
            parsed = parser(cleaned)
            if all(k in parsed for k in ("target_level", "time_estimate",
                                          "topics", "resources", "action_plan")):
                return {
                    "target_level":  str(parsed["target_level"]),
                    "time_estimate": str(parsed["time_estimate"]),
                    "topics":        [str(t) for t in parsed["topics"]],
                    "resources":     parsed["resources"] if isinstance(parsed["resources"], list) else [],
                    "action_plan":   [str(s) for s in parsed["action_plan"]],
                }
        except (ValueError, SyntaxError, json.JSONDecodeError, KeyError):
            continue
    return {
        "target_level":  to_lvl,
        "time_estimate": "4–6 weeks",
        "topics":        [f"Core concepts of {skill}", f"Hands-on practice with {skill}",
                          f"Advanced {skill} patterns", "Real-world project"],
        "resources":     [{"title": f"Official {skill} Documentation",
                            "url": "https://google.com", "type": "Docs"}],
        "action_plan":   ["Week 1: Study core concepts", "Week 2: Build a small project",
                          "Week 3: Explore advanced topics", "Week 4: Complete a capstone project"],
    }


# =============================================================================
# FEATURE 4 — Hiring Recommendation System
# =============================================================================

def generate_hiring_recommendation(skill_scores: dict, missing_skills: list) -> dict:
    """
    Calls Groq to produce a hiring recommendation.
    Returns JSON: { verdict, confidence, reasoning, strengths, concerns }
    """
    client = get_groq_client()
    scores_summary = {k: round(sum(v["scores"]) / len(v["scores"]), 1)
                      for k, v in skill_scores.items() if v["scores"]}
    prompt = f"""You are a senior technical hiring manager. Based on the assessment data below,
provide a hiring recommendation.

Skill Scores (average out of 10):
{json.dumps(scores_summary, indent=2)}

Missing Skills (not assessed):
{json.dumps(missing_skills)}

Return ONLY valid JSON — no explanation, no markdown, no code fences.
Exact format:
{{
  "verdict": "<Strong Hire | Hire | Maybe | No Hire>",
  "confidence": <integer 0-100>,
  "reasoning": "<2-3 sentence overall reasoning>",
  "strengths": ["strength 1", "strength 2", "strength 3"],
  "concerns":  ["concern 1", "concern 2"]
}}

Verdict guide:
  Strong Hire : avg >= 7.5, few/no missing skills
  Hire        : avg 6-7.4, minor gaps
  Maybe       : avg 4-5.9, notable gaps but potential
  No Hire     : avg < 4 or critical skills missing"""
    response = client.chat.completions.create(
        model=GROQ_MODEL, max_tokens=600,
        messages=[{"role": "user", "content": prompt}]
    )
    raw     = response.choices[0].message.content.strip()
    cleaned = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
    for parser in (ast.literal_eval, json.loads):
        try:
            parsed = parser(cleaned)
            if all(k in parsed for k in ("verdict", "confidence", "reasoning", "strengths", "concerns")):
                return {
                    "verdict":    str(parsed["verdict"]),
                    "confidence": max(0, min(100, int(parsed["confidence"]))),
                    "reasoning":  str(parsed["reasoning"]),
                    "strengths":  [str(s) for s in parsed.get("strengths", [])],
                    "concerns":   [str(c) for c in parsed.get("concerns", [])],
                }
        except (ValueError, SyntaxError, json.JSONDecodeError, KeyError):
            pass
    return {
        "verdict": "Maybe", "confidence": 50,
        "reasoning": "Assessment data was insufficient for a complete recommendation.",
        "strengths": [], "concerns": ["Incomplete data"],
    }


# =============================================================================
# FEATURE 2 — Radar Chart (matplotlib)
# =============================================================================

def render_radar_chart(evaluation_results: dict) -> plt.Figure:
    """
    Renders a radar/spider chart of average scores per skill using matplotlib.
    Returns a matplotlib Figure object.
    """
    skills = []
    scores = []
    for skill, evals in evaluation_results.items():
        if evals:
            avg = round(sum(e["score"] for e in evals) / len(evals), 1)
            skills.append(skill)
            scores.append(avg)

    if not skills:
        return None

    N = len(skills)
    angles = [n / float(N) * 2 * math.pi for n in range(N)]
    angles += angles[:1]  # close the polygon
    scores_plot = scores + scores[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    # Draw grid lines
    ax.set_ylim(0, 10)
    ax.set_yticks([2, 4, 6, 8, 10])
    ax.set_yticklabels(["2", "4", "6", "8", "10"], color="#666", fontsize=7)
    ax.yaxis.set_tick_params(labelsize=7)
    ax.grid(color="#30363d", linestyle="--", linewidth=0.6)
    ax.spines["polar"].set_color("#30363d")

    # Plot data
    ax.plot(angles, scores_plot, linewidth=2, linestyle="solid", color="#3498db")
    ax.fill(angles, scores_plot, alpha=0.25, color="#3498db")

    # Add skill labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(
        [s if len(s) <= 12 else s[:10] + "…" for s in skills],
        color="#c9d1d9", fontsize=8, fontweight="bold"
    )

    # Add score dots
    for angle, score, skill in zip(angles[:-1], scores, skills):
        color = "#2ecc71" if score >= 8 else "#f39c12" if score >= 4 else "#e74c3c"
        ax.plot(angle, score, "o", markersize=7, color=color, zorder=5)
        ax.annotate(
            f"{score}", xy=(angle, score),
            xytext=(angle, score + 0.8),
            ha="center", va="center", fontsize=7,
            color=color, fontweight="bold"
        )

    ax.set_title("Skill Score Radar", color="#c9d1d9", fontsize=12,
                 fontweight="bold", pad=20)
    plt.tight_layout()
    return fig


# =============================================================================
# FEATURE 7 — Export Report as PDF
# =============================================================================

def generate_pdf_report(
    candidate_name: str,
    role: str,
    experience: str,
    evaluation_results: dict,
    gap_data: dict,
    learning_plans: dict,
    hiring_rec: dict,
) -> bytes:
    """Generates a PDF assessment report and returns it as bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm
    )
    styles   = getSampleStyleSheet()
    elements = []

    # ── Styles ────────────────────────────────────────────────────────────────
    title_style = ParagraphStyle(
        "title", parent=styles["Title"],
        fontSize=22, textColor=colors.HexColor("#1a73e8"),
        spaceAfter=6, alignment=TA_CENTER
    )
    h1_style = ParagraphStyle(
        "h1", parent=styles["Heading1"],
        fontSize=14, textColor=colors.HexColor("#1a73e8"),
        spaceBefore=14, spaceAfter=6
    )
    h2_style = ParagraphStyle(
        "h2", parent=styles["Heading2"],
        fontSize=11, textColor=colors.HexColor("#333333"),
        spaceBefore=10, spaceAfter=4
    )
    body_style = ParagraphStyle(
        "body", parent=styles["Normal"],
        fontSize=9, textColor=colors.HexColor("#333333"),
        spaceAfter=4, leading=14
    )
    verdict_colors = {
        "Strong Hire": colors.HexColor("#1a8a2e"),
        "Hire":        colors.HexColor("#2e7d32"),
        "Maybe":       colors.HexColor("#e65100"),
        "No Hire":     colors.HexColor("#b71c1c"),
    }

    # ── Header ────────────────────────────────────────────────────────────────
    elements.append(Paragraph("🧠 AI Skill Assessment Report", title_style))
    elements.append(Spacer(1, 0.3*cm))
    elements.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor("#1a73e8")))
    elements.append(Spacer(1, 0.3*cm))

    # Candidate Info Table
    info_data = [
        ["Candidate Name", candidate_name or "—"],
        ["Role Applied",   role or "—"],
        ["Experience",     experience or "—"],
        ["Report Date",    datetime.date.today().strftime("%B %d, %Y")],
    ]
    info_table = Table(info_data, colWidths=[4*cm, 12*cm])
    info_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#e8f0fe")),
        ("FONTNAME",   (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTNAME",   (1,0), (1,-1), "Helvetica"),
        ("FONTSIZE",   (0,0), (-1,-1), 9),
        ("GRID",       (0,0), (-1,-1), 0.5, colors.HexColor("#cccccc")),
        ("ROWBACKGROUNDS", (0,0), (-1,-1),
         [colors.HexColor("#f8f9fa"), colors.white]),
        ("PADDING",    (0,0), (-1,-1), 6),
        ("VALIGN",     (0,0), (-1,-1), "MIDDLE"),
    ]))
    elements.append(info_table)
    elements.append(Spacer(1, 0.5*cm))

    # ── Hiring Recommendation ─────────────────────────────────────────────────
    if hiring_rec:
        elements.append(Paragraph("Hiring Recommendation", h1_style))
        vcolor = verdict_colors.get(hiring_rec.get("verdict", "Maybe"),
                                    colors.HexColor("#555"))
        verdict_style = ParagraphStyle(
            "verdict", parent=styles["Normal"],
            fontSize=16, textColor=vcolor,
            fontName="Helvetica-Bold", alignment=TA_CENTER, spaceAfter=4
        )
        elements.append(Paragraph(
            f"Verdict: {hiring_rec.get('verdict', '—')}  |  "
            f"Confidence: {hiring_rec.get('confidence', 0)}%",
            verdict_style
        ))
        elements.append(Paragraph(hiring_rec.get("reasoning", ""), body_style))

        if hiring_rec.get("strengths"):
            elements.append(Paragraph("Strengths:", h2_style))
            for s in hiring_rec["strengths"]:
                elements.append(Paragraph(f"• {s}", body_style))

        if hiring_rec.get("concerns"):
            elements.append(Paragraph("Concerns:", h2_style))
            for c in hiring_rec["concerns"]:
                elements.append(Paragraph(f"• {c}", body_style))
        elements.append(Spacer(1, 0.3*cm))

    # ── Skill Scores ──────────────────────────────────────────────────────────
    elements.append(Paragraph("Skill Assessment Scores", h1_style))
    score_rows = [["Skill", "Avg Score", "Level", "Status"]]
    for skill, evals in evaluation_results.items():
        if evals:
            avg   = round(sum(e["score"] for e in evals) / len(evals), 1)
            level = evals[-1].get("level", "—")
            status = "Strong" if avg >= 8 else "Moderate" if avg >= 4 else "Weak"
            score_rows.append([skill, f"{avg}/10", level, status])
    if len(score_rows) > 1:
        score_table = Table(score_rows, colWidths=[5*cm, 3*cm, 4*cm, 4*cm])
        score_table.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (-1,0), colors.HexColor("#1a73e8")),
            ("TEXTCOLOR",     (0,0), (-1,0), colors.white),
            ("FONTNAME",      (0,0), (-1,0), "Helvetica-Bold"),
            ("FONTNAME",      (0,1), (-1,-1), "Helvetica"),
            ("FONTSIZE",      (0,0), (-1,-1), 9),
            ("GRID",          (0,0), (-1,-1), 0.5, colors.HexColor("#cccccc")),
            ("ROWBACKGROUNDS",(0,1), (-1,-1),
             [colors.HexColor("#f8f9fa"), colors.white]),
            ("PADDING",       (0,0), (-1,-1), 6),
            ("ALIGN",         (1,0), (1,-1), "CENTER"),
            ("ALIGN",         (3,0), (3,-1), "CENTER"),
        ]))
        elements.append(score_table)
    else:
        elements.append(Paragraph("No skills assessed yet.", body_style))
    elements.append(Spacer(1, 0.4*cm))

    # ── Gap Analysis ──────────────────────────────────────────────────────────
    elements.append(Paragraph("Gap Analysis", h1_style))
    if gap_data.get("missing_skills"):
        elements.append(Paragraph("Missing Skills:", h2_style))
        elements.append(Paragraph(
            ", ".join(gap_data["missing_skills"]), body_style
        ))
    if gap_data.get("weak_skills"):
        elements.append(Paragraph("Weak Skills:", h2_style))
        for e in gap_data["weak_skills"]:
            elements.append(Paragraph(
                f"• {e['skill']} — {e['avg_score']}/10 ({e['level']})", body_style
            ))
    elements.append(Spacer(1, 0.3*cm))

    # ── Learning Plans ────────────────────────────────────────────────────────
    if learning_plans:
        elements.append(Paragraph("Learning Plans", h1_style))
        for skill, plan in learning_plans.items():
            elements.append(Paragraph(f"{skill}", h2_style))
            elements.append(Paragraph(
                f"Target: {plan.get('target_level','—')}  |  "
                f"Time: {plan.get('time_estimate','—')}",
                body_style
            ))
            if plan.get("topics"):
                elements.append(Paragraph(
                    "Topics: " + " → ".join(plan["topics"][:4]), body_style
                ))
            elements.append(Spacer(1, 0.2*cm))

    doc.build(elements)
    buffer.seek(0)
    return buffer.read()


# =============================================================================
# MAIN APP
# =============================================================================

def main():
    st.set_page_config(
        page_title="AI Skill Assessor",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ── Global CSS ────────────────────────────────────────────────────────────
    st.markdown("""
    <style>
      .skill-card {
        padding: 10px 14px; margin: 5px 0;
        border-radius: 8px; font-size: 0.88em; line-height: 1.5;
      }
      .pill {
        display: inline-block; padding: 3px 10px;
        border-radius: 20px; font-size: 0.78em;
        font-weight: 600; margin: 2px 3px;
      }
      .verdict-card {
        padding: 20px 24px; border-radius: 12px;
        margin: 10px 0; text-align: center;
      }
      .block-container { padding-top: 1.2rem !important; }
      #MainMenu, footer { visibility: hidden; }
    </style>
    """, unsafe_allow_html=True)

    # ── Session State ─────────────────────────────────────────────────────────
    DEFAULTS = {
        "jd_skills":             [],
        "resume_skills":         [],
        "matched_skills":        [],
        "missing_skills":        [],
        "extra_skills":          [],
        "questions_bank":        {},
        "assessment_started":    False,
        "current_skill_index":   0,
        "chat_history":          [],
        "question_index":        0,
        "current_level":         "easy",   # adaptive tracking
        "answers":               {},
        "chat_active":           False,
        "evaluation_results":    {},
        "learning_plans":        {},
        "extraction_done":       False,
        "hiring_recommendation": None,
        "self_ratings":          {},        # FEATURE 8
        "self_ratings_done":     False,
        "candidate_name":        "",        # FEATURE 6
        "candidate_role":        "",
        "candidate_exp":         "",
        "app_mode":              "Recruiter",  # FEATURE 9
        "q_start_time":          None,      # FEATURE 11 timer
    }
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v

    QUESTION_LEVELS = ["easy", "medium", "hard"]
    LEVEL_LABELS    = {"easy": "🟢 Easy", "medium": "🟡 Medium", "hard": "🔴 Hard"}
    TYPE_ICONS      = {"free": "🆓", "paid": "💳", "book": "📖",
                       "course": "🎓", "docs": "📄", "video": "▶️"}
    QUESTION_TIME_LIMIT = 120  # seconds per question

    # ── Helpers ───────────────────────────────────────────────────────────────
    def score_color(score: float) -> str:
        if score >= 8: return "#2ecc71"
        if score >= 4: return "#f39c12"
        return "#e74c3c"

    def score_label(score: float) -> str:
        if score >= 8: return "Strong"
        if score >= 4: return "Moderate"
        return "Weak"

    def progress_bar_html(score: float, max_score: float = 10) -> str:
        pct   = int((score / max_score) * 100)
        color = score_color(score)
        return (
            f"<div style='background:#2d2d2d; border-radius:6px; height:10px; "
            f"overflow:hidden; margin:4px 0 2px'>"
            f"<div style='width:{pct}%; background:{color}; height:100%; "
            f"border-radius:6px; transition:width 0.4s'></div></div>"
            f"<div style='font-size:0.75em; color:{color}'>"
            f"<b>{score}/10</b> &nbsp;·&nbsp; {score_label(score)}</div>"
        )

    def skill_chip(label: str, color: str, bg: str) -> str:
        return (
            f"<span class='pill' style='background:{bg}; color:{color}'>"
            f"{label}</span>"
        )

    # =========================================================================
    # SIDEBAR
    # =========================================================================
    with st.sidebar:
        st.image(
            "https://img.icons8.com/fluency/96/000000/artificial-intelligence.png",
            width=56,
        )
        st.title("AI Skill Assessor")
        st.caption("Powered by Groq · LLaMA 3.3 70B")
        st.divider()

        # ── FEATURE 9 — Mode Toggle ──────────────────────────────────────────
        st.markdown("### ⚙️ Mode")
        app_mode = st.radio(
            "mode", ["Candidate Mode", "Recruiter Mode"],
            index=0 if st.session_state["app_mode"] == "Candidate" else 1,
            horizontal=True, label_visibility="collapsed"
        )
        st.session_state["app_mode"] = "Candidate" if "Candidate" in app_mode else "Recruiter"
        st.divider()

        # ── FEATURE 6 — Candidate Profile ────────────────────────────────────
        st.markdown("### 👤 Candidate Profile")
        st.session_state["candidate_name"] = st.text_input(
            "Candidate Name", value=st.session_state["candidate_name"],
            placeholder="e.g. Jane Smith"
        )
        st.session_state["candidate_role"] = st.text_input(
            "Role Applied For", value=st.session_state["candidate_role"],
            placeholder="e.g. Senior Python Engineer"
        )
        st.session_state["candidate_exp"] = st.text_input(
            "Years of Experience", value=st.session_state["candidate_exp"],
            placeholder="e.g. 5 years"
        )
        st.divider()

        st.markdown("### 📋 Job Description")
        jd_text = st.text_area(
            label="jd", label_visibility="collapsed",
            placeholder="Paste the Job Description here…",
            height=160, key="jd_input"
        )

        # ── FEATURE 1 — PDF Resume Upload ────────────────────────────────────
        st.markdown("### 📄 Resume")
        resume_input_mode = st.radio(
            "Input", ["Upload PDF", "Paste Text"],
            horizontal=True, label_visibility="collapsed"
        )
        resume_text = ""
        if resume_input_mode == "Upload PDF":
            uploaded_pdf = st.file_uploader(
                "Upload Resume PDF", type=["pdf"],
                label_visibility="collapsed"
            )
            if uploaded_pdf:
                try:
                    resume_text = extract_text_from_pdf(uploaded_pdf)
                    st.caption(f"✅ Extracted ~{len(resume_text.split())} words from PDF")
                except Exception as e:
                    st.error(f"PDF error: {e}")
        else:
            resume_text = st.text_area(
                label="resume", label_visibility="collapsed",
                placeholder="Paste the candidate's Resume here…",
                height=160, key="resume_input"
            )

        submit = st.button("🚀 Analyse Skills", use_container_width=True, type="primary")

        if st.session_state["extraction_done"]:
            st.divider()
            matched  = st.session_state["matched_skills"]
            missing  = st.session_state["missing_skills"]
            jd_s     = st.session_state["jd_skills"]
            coverage = round(len(matched) / len(jd_s) * 100) if jd_s else 0
            st.markdown("**📊 Quick Stats**")
            st.metric("JD Skills",     len(jd_s))
            st.metric("Resume Skills", len(st.session_state["resume_skills"]))
            st.metric("JD Coverage",   f"{coverage}%")
            st.metric("Skill Gaps",    len(missing))

            # ── FEATURE 10 — Save Session as JSON ────────────────────────────
            st.divider()
            session_data = {
                "candidate":          {
                    "name":       st.session_state["candidate_name"],
                    "role":       st.session_state["candidate_role"],
                    "experience": st.session_state["candidate_exp"],
                },
                "evaluation_results": {
                    k: v for k, v in st.session_state["evaluation_results"].items()
                },
                "answers":            st.session_state["answers"],
                "learning_plans":     st.session_state["learning_plans"],
                "hiring_recommendation": st.session_state["hiring_recommendation"],
                "self_ratings":       st.session_state["self_ratings"],
                "exported_at":        datetime.datetime.now().isoformat(),
            }
            st.download_button(
                "💾 Export Session JSON",
                data=json.dumps(session_data, indent=2),
                file_name=f"assessment_{datetime.date.today()}.json",
                mime="application/json",
                use_container_width=True
            )

    # =========================================================================
    # SUBMIT — Extract & Match
    # =========================================================================
    if submit:
        if not jd_text.strip() or not resume_text.strip():
            st.warning("⚠️  Please fill in the Job Description and provide a Resume.")
            st.stop()

        with st.spinner("🔍 Extracting skills with AI…"):
            try:
                jd_skills     = extract_skills(jd_text)
                resume_skills = extract_skills(resume_text)
            except ValueError as ve:
                st.error(f"🔑 {ve}"); st.stop()
            except Exception as e:
                err = str(e).lower()
                if "auth" in err or "401" in err:
                    st.error("🔐 Invalid GROQ_API_KEY.")
                elif "rate" in err or "429" in err:
                    st.error("⏳ Rate limit hit — wait a moment and retry.")
                else:
                    st.error(f"❌ {e}")
                st.stop()

        match = match_skills(jd_skills, resume_skills)
        for key, val in {
            "jd_skills":             jd_skills,
            "resume_skills":         resume_skills,
            "matched_skills":        match["matched_skills"],
            "missing_skills":        match["missing_skills"],
            "extra_skills":          match["extra_skills"],
            "questions_bank":        {},
            "assessment_started":    False,
            "current_skill_index":   0,
            "chat_history":          [],
            "question_index":        0,
            "current_level":         "easy",
            "answers":               {},
            "chat_active":           False,
            "evaluation_results":    {},
            "learning_plans":        {},
            "extraction_done":       True,
            "hiring_recommendation": None,
            "self_ratings":          {},
            "self_ratings_done":     False,
            "q_start_time":          None,
        }.items():
            st.session_state[key] = val
        st.rerun()

    # =========================================================================
    # LANDING SCREEN
    # =========================================================================
    if not st.session_state["extraction_done"]:
        st.markdown(
            "<h1 style='text-align:center; margin-top:80px'>🧠 AI Skill Assessment System</h1>",
            unsafe_allow_html=True
        )
        st.markdown(
            "<p style='text-align:center; color:#aaa; font-size:1.1em'>"
            "Paste a Job Description and Resume in the sidebar, then click "
            "<b>Analyse Skills</b> to begin.</p>",
            unsafe_allow_html=True
        )
        cols = st.columns(4)
        for col, (icon, title, desc) in zip(cols, [
            ("📋", "Skill Overview",  "Extract & match skills from JD vs Resume"),
            ("🎤", "Live Assessment", "Conversational AI interview per skill"),
            ("🔍", "Gap Analysis",    "Radar chart + score-based gap identification"),
            ("📚", "Learning Plan",   "Personalised roadmap + PDF export"),
        ]):
            with col:
                st.markdown(
                    f"<div style='text-align:center; padding:20px; border-radius:10px; "
                    f"background:#1a1a2e; border:1px solid #333'>"
                    f"<div style='font-size:2em'>{icon}</div>"
                    f"<div style='font-weight:700; margin:8px 0 4px'>{title}</div>"
                    f"<div style='color:#aaa; font-size:0.85em'>{desc}</div></div>",
                    unsafe_allow_html=True
                )
        st.stop()

    # ── Pull state ────────────────────────────────────────────────────────────
    jd_skills     = st.session_state["jd_skills"]
    resume_skills = st.session_state["resume_skills"]
    matched       = st.session_state["matched_skills"]
    missing_match = st.session_state["missing_skills"]
    extra         = st.session_state["extra_skills"]
    app_mode      = st.session_state["app_mode"]
    cand_name     = st.session_state["candidate_name"] or "Candidate"
    cand_role     = st.session_state["candidate_role"] or "Role"

    # ── App header ────────────────────────────────────────────────────────────
    coverage  = round(len(matched) / len(jd_skills) * 100) if jd_skills else 0
    cov_color = score_color(coverage / 10)

    header_name = f"**{cand_name}** · {cand_role}" if st.session_state["candidate_name"] else ""
    st.markdown(
        f"<h2 style='margin-bottom:0'>🧠 AI Skill Assessment Dashboard</h2>"
        f"<p style='color:#aaa; margin-top:4px'>"
        f"{header_name + ' &nbsp;·&nbsp; ' if header_name else ''}"
        f"JD Coverage: <b style='color:{cov_color}'>{coverage}%</b> &nbsp;·&nbsp; "
        f"{len(matched)} matched &nbsp;·&nbsp; {len(missing_match)} missing &nbsp;·&nbsp; "
        f"{len(extra)} extra &nbsp;·&nbsp; "
        f"<span style='color:#3498db'>{'👤 Candidate' if app_mode == 'Candidate' else '🔍 Recruiter'} Mode</span>"
        f"</p>",
        unsafe_allow_html=True
    )
    st.markdown(
        f"<div style='background:#2d2d2d; border-radius:8px; height:12px; overflow:hidden'>"
        f"<div style='width:{coverage}%; background:{cov_color}; height:100%; border-radius:8px'>"
        f"</div></div>",
        unsafe_allow_html=True
    )
    st.markdown("")

    # =========================================================================
    # TABS
    # =========================================================================
    tab1, tab2, tab3, tab4 = st.tabs([
        "📋  Skill Overview",
        "🎤  Live Assessment",
        "🔍  Gap Analysis",
        "📚  Learning Plan",
    ])

    # =========================================================================
    # TAB 1 — SKILL OVERVIEW
    # =========================================================================
    with tab1:
        st.markdown("### 📋 Skill Overview")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("JD Skills",     len(jd_skills))
        m2.metric("Resume Skills", len(resume_skills))
        m3.metric("✅ Matched",     len(matched))
        m4.metric("❌ Missing",     len(missing_match))
        m5.metric("➕ Extra",       len(extra))
        st.divider()

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("#### ✅ Matched Skills")
            st.caption("Present in both JD and Resume")
            for s in matched:
                st.markdown(
                    f"<div class='skill-card' style='border-left:4px solid #2ecc71; "
                    f"background:#0d2818'>✅ {s}</div>",
                    unsafe_allow_html=True
                )
            if not matched:
                st.info("No overlapping skills.")

        with c2:
            st.markdown("#### ❌ Missing Skills")
            st.caption("Required by JD — absent from Resume")
            for s in missing_match:
                st.markdown(
                    f"<div class='skill-card' style='border-left:4px solid #e74c3c; "
                    f"background:#2d0a0a'>❌ {s}</div>",
                    unsafe_allow_html=True
                )
            if not missing_match:
                st.success("No missing skills!")

        with c3:
            st.markdown("#### ➕ Extra Skills")
            st.caption("On Resume — not required by JD")
            for s in extra:
                st.markdown(
                    f"<div class='skill-card' style='border-left:4px solid #3498db; "
                    f"background:#0a1628'>➕ {s}</div>",
                    unsafe_allow_html=True
                )
            if not extra:
                st.info("No extra skills.")

        st.divider()
        st.markdown(f"#### 🎯 JD Coverage — {coverage}%")
        st.progress(coverage / 100,
                    text=f"{len(matched)} of {len(jd_skills)} required skills matched")

    # =========================================================================
    # TAB 2 — LIVE ASSESSMENT
    # =========================================================================
    with tab2:
        st.markdown("### 🎤 Live Skill Assessment")

        if not matched:
            st.warning("No matched skills found. Update the JD/Resume and re-analyse.")
            st.stop()

        def _get_q(skill, level, num, total_s, bank=None):
            # Use provided bank dict first; fall back to session state
            source = bank if bank is not None else st.session_state.get("questions_bank", {})
            q = source.get(skill, {}).get(level, f"Tell me about your experience with {skill}.")
            return (
                f"**Skill {num}/{total_s} — `{skill}`** &nbsp;|&nbsp; "
                f"{LEVEL_LABELS[level]}\n\n{q}"
            )

        # ── FEATURE 8 — Self Rating before assessment ─────────────────────────
        if not st.session_state["assessment_started"]:
            if not st.session_state["self_ratings_done"]:
                st.markdown(
                    f"<div style='padding:16px; border-radius:10px; background:#1a1a2e; "
                    f"border:1px solid #333; margin-bottom:16px'>"
                    f"<b>📝 Step 1: Rate yourself on each matched skill (1=Beginner, 5=Expert)</b><br>"
                    f"<span style='color:#aaa; font-size:0.88em'>This will be compared against AI scores after assessment.</span>"
                    f"</div>",
                    unsafe_allow_html=True
                )
                self_ratings = {}
                for skill in matched:
                    self_ratings[skill] = st.slider(
                        f"Your confidence in **{skill}**",
                        min_value=1, max_value=5,
                        value=st.session_state["self_ratings"].get(skill, 3),
                        key=f"self_{skill}"
                    )
                if st.button("✅ Confirm Self-Ratings & Continue", type="primary",
                              use_container_width=True):
                    st.session_state["self_ratings"]     = self_ratings
                    st.session_state["self_ratings_done"] = True
                    st.rerun()
            else:
                st.markdown(
                    f"<div style='padding:20px; border-radius:10px; background:#1a1a2e; "
                    f"border:1px solid #333; text-align:center'>"
                    f"<div style='font-size:1.5em; margin-bottom:8px'>🎯</div>"
                    f"<div style='font-size:1.1em; font-weight:600'>Ready to assess "
                    f"<span style='color:#3498db'>{len(matched)}</span> skill(s)</div>"
                    f"<div style='color:#aaa; margin-top:6px; font-size:0.9em'>"
                    f"Adaptive questioning · ⏱ {QUESTION_TIME_LIMIT}s per question</div></div>",
                    unsafe_allow_html=True
                )
                st.markdown("")
                if st.button("▶️ Start Assessment", use_container_width=True,
                              type="primary", key="btn_start"):
                    with st.spinner("⚙️ Generating questions for all skills…"):
                        bank = {}
                        for s in matched:
                            try:
                                bank[s] = generate_questions(s)
                            except Exception:
                                bank[s] = {
                                    "easy":   f"What is {s} and when would you use it?",
                                    "medium": f"Describe a project where you applied {s}.",
                                    "hard":   f"What are the tradeoffs of scaling {s}?",
                                }
                    opening = (
                        f"👋 Hi{' ' + cand_name if cand_name != 'Candidate' else ''}! "
                        f"I'll assess **{len(matched)} skill(s)** today with adaptive questions. "
                        f"You have **{QUESTION_TIME_LIMIT}s** per question. Let's go!\n\n"
                        + _get_q(matched[0], "easy", 1, len(matched), bank=bank)
                    )
                    st.session_state.update({
                        "questions_bank":      bank,
                        "assessment_started":  True,
                        "current_skill_index": 0,
                        "question_index":      0,
                        "current_level":       "easy",
                        "answers":             {s: [] for s in matched},
                        "evaluation_results":  {s: [] for s in matched},
                        "chat_history":        [{"role": "assistant", "content": opening}],
                        "chat_active":         True,
                        "q_start_time":        time.time(),
                    })
                    st.rerun()

        # ── ACTIVE CHAT ───────────────────────────────────────────────────────
        else:
            total    = len(matched)
            s_idx    = st.session_state["current_skill_index"]
            q_idx    = st.session_state["question_index"]
            all_done = s_idx >= total

            q_done  = min(s_idx * 3 + (q_idx if not all_done else 3), total * 3)
            q_total = total * 3
            st.progress(q_done / q_total,
                        text=f"Progress: {q_done}/{q_total} questions answered")

            # ── FEATURE 11 — Timer ────────────────────────────────────────────
            if not all_done and st.session_state["q_start_time"]:
                elapsed = int(time.time() - st.session_state["q_start_time"])
                remaining = max(0, QUESTION_TIME_LIMIT - elapsed)
                timer_color = "#e74c3c" if remaining < 20 else "#f39c12" if remaining < 60 else "#2ecc71"
                timer_ph = st.empty()
                timer_ph.markdown(
                    f"<div style='text-align:right; color:{timer_color}; "
                    f"font-size:0.9em; font-weight:600'>⏱ Time remaining: {remaining}s</div>",
                    unsafe_allow_html=True
                )
                if remaining == 0:
                    # Auto-submit with "no answer" when time expires
                    skill   = matched[s_idx]
                    level   = st.session_state["current_level"]
                    q_txt   = (
                        st.session_state.get("questions_bank", {})
                        .get(skill, {})
                        .get(level, f"Question about {skill}.")
                    )
                    ev      = {"score": 0, "level": "Beginner", "feedback": "Time expired — no answer submitted."}
                    st.session_state["evaluation_results"][skill].append(ev)
                    st.session_state["answers"][skill].append("[TIME EXPIRED]")
                    st.session_state["chat_history"].append(
                        {"role": "user", "content": "⏱ [Time expired]"}
                    )

                    # Advance (always move forward on timeout)
                    next_lv = get_next_level(0, level)
                    new_q_idx = q_idx + 1
                    new_s_idx = s_idx
                    if new_q_idx >= 3:
                        new_q_idx, new_s_idx = 0, s_idx + 1

                    st.session_state["question_index"]      = new_q_idx
                    st.session_state["current_skill_index"] = new_s_idx
                    st.session_state["current_level"]       = next_lv if new_q_idx != 0 else "easy"
                    st.session_state["q_start_time"]        = time.time()

                    if new_s_idx >= total:
                        reply = "⏱ Time expired.\n\n✅ All done! Check the other tabs."
                    elif new_q_idx == 0:
                        reply = f"⏱ Time expired. Moving to **`{matched[new_s_idx]}`**.\n\n" + \
                                _get_q(matched[new_s_idx], "easy", new_s_idx + 1, total)
                    else:
                        reply = f"⏱ Time expired.\n\n" + \
                                _get_q(skill, QUESTION_LEVELS[new_q_idx], s_idx + 1, total)

                    st.session_state["chat_history"].append({"role": "assistant", "content": reply})
                    st.rerun()

            # Chat history
            for msg in st.session_state["chat_history"]:
                with st.chat_message(msg["role"],
                                     avatar="🤖" if msg["role"] == "assistant" else "🧑"):
                    st.markdown(msg["content"])

            if all_done:
                st.success("🎉 All questions answered! Switch to **Gap Analysis** or **Learning Plan** tabs.")
            else:
                user_input = st.chat_input("Type your answer and press Enter…")
                if user_input:
                    skill    = matched[s_idx]
                    level    = st.session_state["current_level"]
                    question = (
                        st.session_state.get("questions_bank", {})
                        .get(skill, {})
                        .get(level, f"Tell me about your experience with {skill}.")
                    )

                    st.session_state["chat_history"].append(
                        {"role": "user", "content": user_input}
                    )
                    st.session_state["answers"][skill].append(user_input)

                    with st.spinner("🧠 Evaluating…"):
                        try:
                            ev = evaluate_answer(skill, question, user_input)
                        except Exception:
                            ev = {"score": 5, "level": "Intermediate", "feedback": "Answer recorded."}

                    st.session_state["evaluation_results"][skill].append(ev)

                    # ── FEATURE 3 — Adaptive next level ──────────────────────
                    next_level = get_next_level(ev["score"], level)

                    bar = "🟩" * ev["score"] + "⬜" * (10 - ev["score"])

                    # Recruiter mode shows scores; Candidate mode hides them
                    if app_mode == "Recruiter":
                        fb = (
                            f"\n\n---\n**📊** {bar} **{ev['score']}/10** "
                            f"&nbsp;·&nbsp; {ev['level']}\n\n"
                            f"_{ev['feedback']}_\n\n---"
                        )
                    else:
                        fb = f"\n\n_{ev['feedback']}_\n\n---"

                    # Determine next question position
                    new_q_idx = q_idx + 1
                    new_s_idx = s_idx
                    if new_q_idx >= 3:
                        new_q_idx, new_s_idx = 0, s_idx + 1

                    st.session_state["question_index"]      = new_q_idx
                    st.session_state["current_skill_index"] = new_s_idx
                    st.session_state["current_level"]       = next_level if new_q_idx != 0 else "easy"
                    st.session_state["q_start_time"]        = time.time()

                    if new_s_idx >= total:
                        reply = fb + "\n\n✅ All done! Check the other tabs for your results."
                    elif new_q_idx == 0:
                        reply = fb + f"\n\nMoving to **`{matched[new_s_idx]}`**.\n\n" + \
                                _get_q(matched[new_s_idx], "easy", new_s_idx + 1, total)
                    else:
                        reply = fb + "\n\n" + _get_q(skill, next_level, s_idx + 1, total)

                    st.session_state["chat_history"].append(
                        {"role": "assistant", "content": reply}
                    )
                    st.rerun()

    # =========================================================================
    # TAB 3 — GAP ANALYSIS
    # =========================================================================
    with tab3:
        st.markdown("### 🔍 Gap Analysis")
        eval_res = st.session_state["evaluation_results"]

        if not any(eval_res.values()):
            st.info("Complete the **Live Assessment** first to see gap analysis.")
        else:
            gap       = analyze_gaps(jd_skills, eval_res)
            g_missing = gap["missing_skills"]
            g_weak    = gap["weak_skills"]
            g_mod     = gap["moderate_skills"]
            g_strong  = gap["strong_skills"]

            # ── FEATURE 4 — Hiring Recommendation Card ────────────────────────
            skill_scores_for_rec = {
                skill: {"scores": [e["score"] for e in evals]}
                for skill, evals in eval_res.items() if evals
            }

            rec_col, _ = st.columns([3, 1])
            with rec_col:
                if st.session_state["hiring_recommendation"] is None:
                    if st.button("🤖 Generate Hiring Recommendation", type="primary",
                                  use_container_width=True, key="btn_rec"):
                        with st.spinner("Analysing candidate profile…"):
                            try:
                                rec = generate_hiring_recommendation(skill_scores_for_rec, g_missing)
                            except Exception as e:
                                rec = {
                                    "verdict": "Maybe", "confidence": 0,
                                    "reasoning": f"Could not generate recommendation: {e}",
                                    "strengths": [], "concerns": [],
                                }
                        st.session_state["hiring_recommendation"] = rec
                        st.rerun()

            rec = st.session_state["hiring_recommendation"]
            if rec:
                VERDICT_STYLE = {
                    "Strong Hire": ("#0a2d14", "#2ecc71"),
                    "Hire":        ("#0d2818", "#27ae60"),
                    "Maybe":       ("#2d1f00", "#f39c12"),
                    "No Hire":     ("#2d0a0a", "#e74c3c"),
                }
                bg, fg = VERDICT_STYLE.get(rec["verdict"], ("#1a1a2e", "#aaa"))

                if app_mode == "Recruiter":
                    st.markdown(
                        f"<div class='verdict-card' style='background:{bg}; border:2px solid {fg}'>"
                        f"<div style='font-size:1.8em; font-weight:800; color:{fg}'>"
                        f"{rec['verdict']}</div>"
                        f"<div style='color:#aaa; font-size:0.88em; margin:4px 0'>Confidence: "
                        f"<b style='color:{fg}'>{rec['confidence']}%</b></div>"
                        f"<div style='color:#ccc; margin-top:8px; font-size:0.9em'>"
                        f"{rec['reasoning']}</div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                    rc1, rc2 = st.columns(2)
                    with rc1:
                        if rec["strengths"]:
                            st.markdown("**💪 Strengths**")
                            for s in rec["strengths"]:
                                st.markdown(f"✅ {s}")
                    with rc2:
                        if rec["concerns"]:
                            st.markdown("**⚠️ Concerns**")
                            for c in rec["concerns"]:
                                st.markdown(f"🔴 {c}")
                else:
                    # Candidate mode: show encouraging message, not verdict
                    st.info("📊 Your assessment has been evaluated. Check the Learning Plan tab for improvement tips!")

                st.divider()

            # ── FEATURE 2 — Radar Chart ───────────────────────────────────────
            assessed_skills = g_weak + g_mod + g_strong
            if assessed_skills:
                radar_fig = render_radar_chart(eval_res)
                if radar_fig:
                    rc1, rc2 = st.columns([1, 1])
                    with rc1:
                        st.pyplot(radar_fig, use_container_width=True)
                        plt.close(radar_fig)
                    with rc2:
                        # Summary metrics — 2 rows × 2 cols
                        mb1, mb2 = st.columns(2)
                        mb1.metric("❌ Missing",  len(g_missing))
                        mb2.metric("🔴 Weak",     len(g_weak))
                        mb1.metric("🟡 Moderate", len(g_mod))
                        mb2.metric("🟢 Strong",   len(g_strong))

                        # ── FEATURE 8 — Self vs AI Score comparison ───────────
                        if app_mode == "Recruiter" and st.session_state["self_ratings"]:
                            st.markdown("##### 📊 Self vs AI Scores")
                            cmp_data = []
                            for skill in matched:
                                evals = eval_res.get(skill, [])
                                if evals:
                                    ai_avg  = round(sum(e["score"] for e in evals) / len(evals), 1)
                                    self_r  = st.session_state["self_ratings"].get(skill, "—")
                                    self_10 = self_r * 2 if isinstance(self_r, int) else "—"
                                    delta   = round(ai_avg - self_10, 1) if isinstance(self_10, (int, float)) else "—"
                                    cmp_data.append({
                                        "Skill": skill,
                                        "Self (×2)": self_10,
                                        "AI /10":    ai_avg,
                                        "Delta":     delta,
                                    })
                            if cmp_data:
                                # Render comparison as HTML table (no pandas needed)
                                def _delta_color(d):
                                    if isinstance(d, float) and d < 0: return "#e74c3c"
                                    if isinstance(d, float) and d > 0: return "#2ecc71"
                                    return "#aaa"

                                rows_html = "".join(
                                    f"<tr>"
                                    f"<td style='padding:6px 10px'>{r['Skill']}</td>"
                                    f"<td style='padding:6px 10px; text-align:center'>{r['Self (×2)']}</td>"
                                    f"<td style='padding:6px 10px; text-align:center'>{r['AI /10']}</td>"
                                    f"<td style='padding:6px 10px; text-align:center; color:{_delta_color(r['Delta'])}'>"
                                    f"{r['Delta']}</td>"
                                    f"</tr>"
                                    for r in cmp_data
                                )
                                st.markdown(
                                    f"<table style='width:100%; border-collapse:collapse; font-size:0.85em'>"
                                    f"<thead><tr style='background:#2d2d2d; color:#aaa'>"
                                    f"<th style='padding:6px 10px; text-align:left'>Skill</th>"
                                    f"<th style='padding:6px 10px'>Self ×2</th>"
                                    f"<th style='padding:6px 10px'>AI /10</th>"
                                    f"<th style='padding:6px 10px'>Delta</th>"
                                    f"</tr></thead><tbody>{rows_html}</tbody></table>",
                                    unsafe_allow_html=True
                                )

            st.divider()

            # ── Score Cards ───────────────────────────────────────────────────
            if assessed_skills:
                st.markdown("#### 📊 Skill-by-Skill Scores")
                for entry in sorted(assessed_skills, key=lambda x: x["avg_score"]):
                    color = score_color(entry["avg_score"])
                    pct   = int(entry["avg_score"] / 10 * 100)
                    sc1, sc2 = st.columns([3, 1])
                    with sc1:
                        st.markdown(
                            f"<div style='margin:2px 0 1px; font-weight:600'>{entry['skill']}</div>"
                            f"<div style='background:#2d2d2d; border-radius:6px; height:10px; overflow:hidden'>"
                            f"<div style='width:{pct}%; background:{color}; height:100%; border-radius:6px'></div>"
                            f"</div>",
                            unsafe_allow_html=True
                        )
                    with sc2:
                        if app_mode == "Recruiter":
                            st.markdown(
                                f"<div style='text-align:right; padding-top:4px'>"
                                f"<b style='color:{color}'>{entry['avg_score']}/10</b>"
                                f"<span style='color:#aaa; font-size:0.8em'> · {entry['level']}</span></div>",
                                unsafe_allow_html=True
                            )
                        else:
                            st.markdown(
                                f"<div style='text-align:right; padding-top:4px; color:{color}'>"
                                f"{score_label(entry['avg_score'])}</div>",
                                unsafe_allow_html=True
                            )
            else:
                st.info("No scored skills yet.")

            st.divider()
            st.markdown("#### 🗂️ Skill Breakdown")
            gc1, gc2, gc3 = st.columns(3)

            def _gap_card(skill_name, score=None, level=None,
                          border="#7f8c8d", bg="#1c1c1c", tag=""):
                score_html = (
                    f"<br>{progress_bar_html(score)}" if score is not None else
                    f"<br><span style='color:#aaa; font-size:0.8em'>Not assessed</span>"
                )
                return (
                    f"<div class='skill-card' style='border-left:4px solid {border}; "
                    f"background:{bg}'>"
                    f"<b>{skill_name}</b>"
                    f"<span style='float:right; font-size:0.75em; color:#aaa'>{tag}</span>"
                    f"{score_html}</div>"
                )

            with gc1:
                st.markdown("##### ❌ Missing")
                for s in g_missing:
                    st.markdown(_gap_card(s, border="#7f8c8d", bg="#1c1c1c", tag="Not assessed"),
                                unsafe_allow_html=True)
                if not g_missing:
                    st.success("None!")

            with gc2:
                st.markdown("##### 🔴 Weak  &  🟡 Moderate")
                for e in g_weak:
                    st.markdown(_gap_card(e["skill"], e["avg_score"] if app_mode == "Recruiter" else None,
                                          e["level"], "#e74c3c", "#2d0a0a", "Needs work"),
                                unsafe_allow_html=True)
                for e in g_mod:
                    st.markdown(_gap_card(e["skill"], e["avg_score"] if app_mode == "Recruiter" else None,
                                          e["level"], "#f39c12", "#2d1f00", "Improvable"),
                                unsafe_allow_html=True)
                if not g_weak and not g_mod:
                    st.success("None!")

            with gc3:
                st.markdown("##### 🟢 Strong")
                for e in g_strong:
                    st.markdown(_gap_card(e["skill"], e["avg_score"] if app_mode == "Recruiter" else None,
                                          e["level"], "#2ecc71", "#0a2d14", "Job-ready"),
                                unsafe_allow_html=True)
                if not g_strong:
                    st.info("No strong skills yet.")

    # =========================================================================
    # TAB 4 — LEARNING PLAN
    # =========================================================================
    with tab4:
        st.markdown("### 📚 Personalised Learning Plan")

        eval_res = st.session_state["evaluation_results"]
        gap      = analyze_gaps(jd_skills, eval_res)

        needs_plan = (
            [{"skill": s, "level": "Missing"} for s in gap["missing_skills"]] +
            [{"skill": e["skill"], "level": e["level"]} for e in gap["weak_skills"]]
        )

        if not needs_plan:
            if not any(eval_res.values()):
                st.info("Complete the **Live Assessment** first to generate learning plans.")
            else:
                st.success("🎉 No learning plans needed — no missing or weak skills found!")
        else:
            plans    = st.session_state["learning_plans"]
            uncached = [e for e in needs_plan if e["skill"] not in plans]

            st.markdown(
                f"<div style='padding:12px 16px; border-radius:8px; background:#1a1a2e; "
                f"border:1px solid #3498db; margin-bottom:16px'>"
                f"📌 Learning plans for <b>{len(needs_plan)}</b> skill(s): "
                + "  ".join(
                    skill_chip(
                        e["skill"],
                        "#e74c3c" if e["level"] == "Missing" else "#f39c12",
                        "#2d0a0a" if e["level"] == "Missing" else "#2d1f00",
                    )
                    for e in needs_plan
                )
                + "</div>",
                unsafe_allow_html=True
            )

            if uncached:
                if st.button(
                    f"🎯 Generate Plans for {len(uncached)} skill(s)",
                    use_container_width=True, type="primary", key="btn_plans"
                ):
                    prog = st.progress(0, text="Starting…")
                    for i, entry in enumerate(needs_plan):
                        if entry["skill"] not in plans:
                            prog.progress(
                                (i + 1) / len(needs_plan),
                                text=f"Building plan: {entry['skill']}…"
                            )
                            try:
                                plans[entry["skill"]] = generate_learning_plan(
                                    entry["skill"], entry["level"]
                                )
                            except Exception:
                                plans[entry["skill"]] = {
                                    "target_level":  "Intermediate",
                                    "time_estimate": "4–6 weeks",
                                    "topics":        [f"Core {entry['skill']} concepts"],
                                    "resources":     [],
                                    "action_plan":   ["Start with official documentation"],
                                }
                    st.session_state["learning_plans"] = plans
                    prog.empty()
                    st.rerun()
            else:
                st.caption("✅ All plans generated — expand each card below.")

            # Render plan cards
            for entry in needs_plan:
                s_name = entry["skill"]
                plan   = plans.get(s_name)
                if not plan:
                    continue

                badge_color = "#e74c3c" if entry["level"] == "Missing" else "#f39c12"
                badge_bg    = "#2d0a0a" if entry["level"] == "Missing" else "#2d1f00"
                badge_label = "❌ Missing" if entry["level"] == "Missing" else "🔴 Weak"

                with st.expander(
                    f"📘 {s_name}   ·   {badge_label}   →   🎯 {plan['target_level']}   "
                    f"·   ⏱ {plan['time_estimate']}",
                    expanded=False
                ):
                    st.markdown(
                        f"<div style='display:flex; gap:10px; flex-wrap:wrap; margin-bottom:12px'>"
                        + skill_chip(badge_label, badge_color, badge_bg)
                        + skill_chip(f"→ {plan['target_level']}", "#2ecc71", "#0a2d14")
                        + skill_chip(f"⏱ {plan['time_estimate']}", "#3498db", "#0a1628")
                        + "</div>",
                        unsafe_allow_html=True
                    )

                    lp1, lp2 = st.columns([1, 1])
                    with lp1:
                        st.markdown("##### 🗺️ Topics to Cover")
                        for i_t, topic in enumerate(plan["topics"], 1):
                            st.markdown(
                                f"<div class='skill-card' style='border-left:3px solid #3498db; "
                                f"background:#0a1628'><b>{i_t}.</b> {topic}</div>",
                                unsafe_allow_html=True
                            )
                        st.markdown("##### 📅 Week-by-Week Action Plan")
                        week_colors = ["#3498db", "#9b59b6", "#e67e22", "#2ecc71", "#e74c3c", "#1abc9c"]
                        for w_i, step in enumerate(plan["action_plan"]):
                            parts = step.split(":", 1)
                            color = week_colors[w_i % len(week_colors)]
                            label = f"<b>{parts[0]}:</b>" if len(parts) == 2 else ""
                            body  = parts[1] if len(parts) == 2 else step
                            st.markdown(
                                f"<div class='skill-card' style='border-left:3px solid {color}; "
                                f"background:#0d0d1a'>{label}{body}</div>",
                                unsafe_allow_html=True
                            )

                    with lp2:
                        st.markdown("##### 🔗 Curated Resources")
                        for res in plan.get("resources", []):
                            rtype = str(res.get("type", "")).lower()
                            icon  = TYPE_ICONS.get(rtype, "🌐")
                            title = res.get("title", "Resource")
                            url   = res.get("url", "#")
                            st.markdown(
                                f"<div class='skill-card' style='border-left:3px solid #e67e22; "
                                f"background:#1e0f00'>"
                                f"{icon} <a href='{url}' target='_blank' "
                                f"style='color:#e67e22; font-weight:600; text-decoration:none'>"
                                f"{title}</a> "
                                f"<span style='color:#777; font-size:0.78em'>[{res.get('type','—')}]</span>"
                                f"</div>",
                                unsafe_allow_html=True
                            )
                        if not plan.get("resources"):
                            st.info("Search official docs and YouTube for this skill.")

                        st.markdown("##### 📊 Plan Summary")
                        st.markdown(
                            f"<div style='padding:16px; border-radius:10px; background:#1a1a2e; "
                            f"border:1px solid #333; text-align:center'>"
                            f"<div style='color:#aaa; font-size:0.85em'>TIME ESTIMATE</div>"
                            f"<div style='font-size:1.6em; font-weight:700; color:#e67e22; "
                            f"margin:4px 0 12px'>{plan['time_estimate']}</div>"
                            f"<div style='border-top:1px solid #333; padding-top:12px; "
                            f"color:#aaa; font-size:0.85em'>TARGET LEVEL</div>"
                            f"<div style='font-size:1.6em; font-weight:700; color:#2ecc71; "
                            f"margin-top:4px'>{plan['target_level']}</div>"
                            f"</div>",
                            unsafe_allow_html=True
                        )

            # ── FEATURE 7 — Export PDF Report ────────────────────────────────
            if plans:
                st.divider()
                st.markdown("### 📥 Export Assessment Report")
                if st.button("📄 Generate PDF Report", use_container_width=True, type="primary",
                              key="btn_pdf"):
                    with st.spinner("Generating PDF report…"):
                        try:
                            pdf_bytes = generate_pdf_report(
                                candidate_name=st.session_state["candidate_name"],
                                role=st.session_state["candidate_role"],
                                experience=st.session_state["candidate_exp"],
                                evaluation_results=eval_res,
                                gap_data=gap,
                                learning_plans=plans,
                                hiring_rec=st.session_state["hiring_recommendation"] or {},
                            )
                            fname = f"assessment_{cand_name.replace(' ','_')}_{datetime.date.today()}.pdf"
                            st.download_button(
                                "⬇️ Download PDF Report",
                                data=pdf_bytes,
                                file_name=fname,
                                mime="application/pdf",
                                use_container_width=True,
                            )
                        except Exception as e:
                            st.error(f"PDF generation failed: {e}")


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    main()