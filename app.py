"""
app.py — Flask Web App (Input Layer)

Routes:
  GET  /         → Show the upload form
  POST /analyze  → Collect inputs, validate, call pipeline, show results

Input modes (mutually exclusive, priority: PDF > Text > Role):
  1. JD as PDF upload
  2. JD as pasted text
  3. Predefined role from dataset
"""

import json
import os

from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

from pdf_extractor import extract_text_from_pdf
from graph import analyze_skill_gap, generate_roadmap, generate_interview_questions, PREDEFINED_ROLES

load_dotenv(override=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max upload


# ==================== Routes ====================

@app.route("/")
def index():
    """Render the input form."""
    role_names = sorted(PREDEFINED_ROLES.keys())
    return render_template("index.html", roles=role_names)


@app.route("/analyze", methods=["POST"])
def analyze():
    """Collect inputs → validate → call pipeline → show results."""

    role_names = sorted(PREDEFINED_ROLES.keys())
    errors = []

    # ---- 1. Resume (always required) ----
    resume_file = request.files.get("resume")
    if not resume_file or resume_file.filename == "":
        errors.append("Resume PDF is required.")
        return render_template("index.html", roles=role_names, errors=errors)

    try:
        resume_text = extract_text_from_pdf(resume_file)
    except Exception as e:
        errors.append(f"Could not read resume PDF: {e}")
        return render_template("index.html", roles=role_names, errors=errors)

    if not resume_text.strip():
        errors.append("Resume PDF appears to be empty or unreadable.")
        return render_template("index.html", roles=role_names, errors=errors)

    # ---- 2. JD Input Detection (priority: PDF > Text > Role) ----
    jd_file = request.files.get("jd_file")
    jd_text_input = request.form.get("jd_text", "").strip()
    selected_role = request.form.get("role", "").strip()
    active_tab = request.form.get("active_tab", "")

    jd_text = ""
    role = ""

    # Detect which input to use based on active tab
    if active_tab == "pdf" and jd_file and jd_file.filename != "":
        # Mode 1: JD PDF
        try:
            jd_text = extract_text_from_pdf(jd_file)
            if not jd_text.strip():
                errors.append("JD PDF appears to be empty or unreadable.")
                return render_template("index.html", roles=role_names, errors=errors)
        except Exception as e:
            errors.append(f"Could not read JD PDF: {e}")
            return render_template("index.html", roles=role_names, errors=errors)

    elif active_tab == "text" and jd_text_input:
        # Mode 2: JD text
        jd_text = jd_text_input

    elif active_tab == "role" and selected_role:
        # Mode 3: Predefined role
        role = selected_role

    else:
        # Fallback: check all fields in priority order
        if jd_file and jd_file.filename != "":
            try:
                jd_text = extract_text_from_pdf(jd_file)
            except Exception:
                pass
        if not jd_text and jd_text_input:
            jd_text = jd_text_input
        if not jd_text and not role and selected_role:
            role = selected_role

    # ---- 3. Validate: at least one JD input ----
    if not jd_text.strip() and not role:
        errors.append("Please provide a Job Description (PDF or text) or select a predefined role.")
        return render_template("index.html", roles=role_names, errors=errors)

    # ---- 4. Check fallback flag ----
    use_fallback = request.form.get("use_fallback") == "on"

    # ---- 5. Call pipeline ----
    try:
        result = analyze_skill_gap(
            resume_text=resume_text,
            jd_text=jd_text,
            role=role,
            use_fallback=use_fallback,
        )
    except Exception as e:
        errors.append(f"Analysis failed: {e}")
        return render_template("index.html", roles=role_names, errors=errors)

    # ---- 6. Render results ----
    return render_template("result.html", result=result, roles=role_names, resume_text=resume_text, jd_text=jd_text)


# ==================== Re-analyze (role switch without re-upload) ====================

@app.route("/reanalyze", methods=["POST"])
def reanalyze():
    """Re-run analysis with a different role, reusing the same resume text."""
    role_names = sorted(PREDEFINED_ROLES.keys())

    resume_text = request.form.get("resume_text", "").strip()
    jd_text = request.form.get("jd_text", "").strip()
    role = request.form.get("role", "").strip()

    if not resume_text:
        return render_template("index.html", roles=role_names,
                               errors=["Resume text is missing. Please start a new analysis."])

    if not role and not jd_text:
        return render_template("index.html", roles=role_names,
                               errors=["Please select a role or provide a JD."])

    try:
        result = analyze_skill_gap(
            resume_text=resume_text,
            jd_text=jd_text,
            role=role,
        )
    except Exception as e:
        return render_template("index.html", roles=role_names,
                               errors=[f"Re-analysis failed: {e}"])

    return render_template("result.html", result=result, roles=role_names,
                           resume_text=resume_text, jd_text=jd_text)


# ==================== Roadmap (user-triggered) ====================

@app.route("/roadmap", methods=["POST"])
def roadmap():
    """Generate learning roadmap from existing analysis state."""
    role = request.form.get("role", "General")
    missing_skills = request.form.get("missing_skills", "")
    matched_skills = request.form.get("matched_skills", "")
    time_available = request.form.get("time_available", "2 months")

    missing_list = [s.strip() for s in missing_skills.split(",") if s.strip()]
    matched_list = [s.strip() for s in matched_skills.split(",") if s.strip()]

    roadmap_steps = generate_roadmap(
        role=role,
        missing_skills=missing_list,
        matched_skills=matched_list,
        time_available=time_available,
    )

    # Serialize RoadmapItem Pydantic objects to plain dicts for Jinja2
    roadmap_dicts = []
    for item in roadmap_steps:
        if hasattr(item, "model_dump"):
            roadmap_dicts.append(item.model_dump())
        elif isinstance(item, dict):
            roadmap_dicts.append(item)
        else:
            # Fallback: legacy string format
            roadmap_dicts.append({
                "timeframe": "",
                "title": str(item),
                "description": "",
                "skills_covered": [],
            })

    return render_template(
        "roadmap.html",
        role=role,
        time_available=time_available,
        roadmap=roadmap_dicts,
        missing_skills=missing_list,
        matched_skills=matched_list,
    )


# ==================== Interview Questions (user-triggered) ====================

@app.route("/interview", methods=["POST"])
def interview():
    """Generate interview questions for selected skills."""
    role = request.form.get("role", "General")
    selected_skills = request.form.getlist("selected_skills")

    if not selected_skills:
        # If none selected, return error via JS (handled in template)
        return render_template(
            "interview.html",
            role=role,
            questions=[],
            selected_skills=[],
            error="Please select at least one skill."
        )

    questions = generate_interview_questions(
        role=role,
        selected_skills=selected_skills,
    )

    return render_template(
        "interview.html",
        role=role,
        questions=questions,
        selected_skills=selected_skills,
        error="",
    )


# ==================== Error Handlers ====================

@app.errorhandler(413)
def too_large(e):
    return render_template(
        "index.html",
        roles=sorted(PREDEFINED_ROLES.keys()),
        errors=["File too large. Maximum upload size is 16MB."]
    ), 413


@app.errorhandler(500)
def server_error(e):
    return render_template(
        "index.html",
        roles=sorted(PREDEFINED_ROLES.keys()),
        errors=["An internal error occurred. Please try again."]
    ), 500


# ==================== Run ====================

if __name__ == "__main__":
    app.run(debug=True, port=5000)
