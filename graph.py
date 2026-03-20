"""
graph.py — Step 9: LangGraph Pipeline

Wires all nodes into a single graph:

  INPUT
    |
  extract_role  (skip if role already set)
    |        |
  extract_jd  extract_resume  (PARALLEL — both depend on role)
    |        |
  normalize
    |
  match
    |
  OUTPUT

For predefined roles: skills are loaded from roles_dataset.json
and injected directly, bypassing the JD extraction LLM node.
"""

import json
import os
from typing import List, TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END

from nodes import (
    extract_role_node,
    extract_jd_skills_node,
    extract_resume_skills_node,
    normalize_node,
    match_node,
    _normalize_one,
    keyword_extract_skills,
    roadmap_node,
    interview_node,
)


# ==================== Load Roles Dataset ====================

_DATASET_PATH = os.path.join(os.path.dirname(__file__), "roles_dataset.json")

def _load_roles_dataset() -> dict:
    """Load roles_dataset.json → {role_name: {skill: weight}}"""
    try:
        with open(_DATASET_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {r["role"]: r["skills"] for r in data["roles"]}
    except Exception as e:
        print(f"WARNING: Could not load roles_dataset.json: {e}")
        return {}

PREDEFINED_ROLES = _load_roles_dataset()


# ==================== Graph State ====================

class SkillGapState(TypedDict):
    """Full state flowing through the graph."""
    # -- Inputs --
    resume_text: str
    jd_text: str
    role: str

    # -- Intermediate --
    # Annotated with operator.add so parallel nodes can both append to these lists
    jd_skills_raw: Annotated[List[str], operator.add]
    resume_skills_raw: Annotated[List[str], operator.add]
    jd_skills: List[str]        # normalized
    resume_skills: List[str]    # normalized

    # -- Outputs --
    matched_skills: List[str]
    missing_skills: List[str]
    implicitly_matched_skills: list   # List[dict] with skill/source/explanation
    summary: str                      # deprecated — kept for compat, always ""
    match_percentage: float
    # weighted match (only when predefined role used)
    jd_weights: dict            # {skill: weight}
    weighted_match_percentage: float
    time_available: str
    # Annotated so both parallel nodes can write errors without conflict
    error: Annotated[str, lambda a, b: b if b else a]



# ==================== Build Graph ====================

def build_graph():
    builder = StateGraph(SkillGapState)

    builder.add_node("extract_role", extract_role_node)
    builder.add_node("extract_jd_skills", extract_jd_skills_node)
    builder.add_node("extract_resume_skills", extract_resume_skills_node)
    builder.add_node("normalize", normalize_node)
    builder.add_node("match", match_node)

    builder.add_edge(START, "extract_role")
    builder.add_edge("extract_role", "extract_jd_skills")
    builder.add_edge("extract_role", "extract_resume_skills")
    builder.add_edge("extract_resume_skills", "normalize")
    builder.add_edge("extract_jd_skills", "normalize")
    builder.add_edge("normalize", "match")
    builder.add_edge("match", END)

    return builder.compile()


# ==================== Public API ====================

def analyze_skill_gap(
    resume_text: str,
    jd_text: str = "",
    role: str = "",
    use_fallback: bool = False,
) -> dict:
    """
    Run the full skill gap analysis pipeline.

    When `role` matches a predefined role in roles_dataset.json:
      - JD skills + weights are loaded from the dataset (no LLM call for JD)
      - Weighted match percentage is also computed

    When `jd_text` is provided:
      - LLM extracts role (if not given) and JD skills
      - All skills have equal weight (no weighting)

    When `use_fallback` is True:
      - Skip LLM entirely; use keyword-based extraction from skills.json
      - Matching is pure set intersection (no implicit matching)

    Args:
        resume_text: Cleaned resume text
        jd_text:     Job description text (optional if role is set)
        role:        Pre-selected role name (optional if jd_text is set)
        use_fallback: If True, use keyword extraction only (no LLM)

    Returns:
        Full SkillGapState dict with matched/missing skills and percentages.
    """

    # ---- FALLBACK MODE: no LLM, keyword-based only ----
    if use_fallback:
        resume_skills = keyword_extract_skills(resume_text)

        if role and role in PREDEFINED_ROLES:
            jd_skills = [_normalize_one(s) for s in PREDEFINED_ROLES[role].keys()]
        elif jd_text.strip():
            jd_skills = keyword_extract_skills(jd_text)
        else:
            jd_skills = []

        jd_set = set(jd_skills)
        resume_set = set(resume_skills)
        matched = sorted(jd_set & resume_set)
        missing = sorted(jd_set - resume_set)
        total = len(jd_set)
        match_pct = round((len(matched) / total) * 100, 2) if total > 0 else 0.0

        return {
            "resume_text": resume_text,
            "jd_text": jd_text,
            "role": role or "General",
            "jd_skills_raw": jd_skills,
            "resume_skills_raw": resume_skills,
            "jd_skills": jd_skills,
            "resume_skills": resume_skills,
            "matched_skills": matched,
            "missing_skills": missing,
            "match_percentage": match_pct,
            "implicitly_matched_skills": [],
            "summary": "",
            "jd_weights": {},
            "weighted_match_percentage": 0.0,
            "time_available": "",
            "error": "Fallback mode: keyword-based extraction (no LLM)",
        }

    graph = build_graph()

    # Check if role maps to predefined dataset
    predefined_skills: dict = {}
    if role and role in PREDEFINED_ROLES:
        predefined_skills = PREDEFINED_ROLES[role]

    initial_state: SkillGapState = {
        "resume_text": resume_text,
        "jd_text": jd_text,
        "role": role,
        "jd_skills_raw": [],
        "resume_skills_raw": [],
        "jd_skills": [],
        "resume_skills": [],
        "matched_skills": [],
        "missing_skills": [],
        "match_percentage": 0.0,
        "jd_weights": {},
        "implicitly_matched_skills": [],
        "summary": "",
        "weighted_match_percentage": 0.0,
        "time_available": "",
        "error": "",
    }

    # --- Predefined role path ---
    if predefined_skills:
        # Normalize the dataset skills and inject them directly
        normalized_jd: dict = {
            _normalize_one(skill): weight
            for skill, weight in predefined_skills.items()
        }

        # Only need to run resume extraction + normalize + match
        # Build a smaller graph just for this path
        builder = StateGraph(SkillGapState)
        builder.add_node("extract_resume_skills", extract_resume_skills_node)
        builder.add_node("normalize", normalize_node)
        builder.add_node("match", match_node)

        builder.add_edge(START, "extract_resume_skills")
        builder.add_edge("extract_resume_skills", "normalize")
        builder.add_edge("normalize", "match")
        builder.add_edge("match", END)

        mini_graph = builder.compile()

        # Pre-inject the dataset's JD skills into state
        initial_state["jd_skills_raw"] = list(normalized_jd.keys())
        result = mini_graph.invoke(initial_state)

        # Compute weighted match score
        total_weight = sum(normalized_jd.values())
        matched_weight = sum(
            normalized_jd.get(s, 0) for s in result["matched_skills"]
        )
        weighted_pct = round((matched_weight / total_weight) * 100, 2) if total_weight > 0 else 0.0

        result["jd_weights"] = normalized_jd
        result["weighted_match_percentage"] = weighted_pct
        return result

    # --- JD text path: full graph with LLM extraction ---
    return graph.invoke(initial_state)


# ==================== Optional: Roadmap (user-triggered) ====================

def generate_roadmap(
    role: str,
    missing_skills: list,
    matched_skills: list,
    time_available: str = "2 months",
) -> list:
    """
    Generate a learning roadmap from existing analysis state.
    Does NOT recompute the pipeline — reuses state directly.

    Args:
        role:            Target role name
        missing_skills:  Skills the user is missing
        matched_skills:  Skills the user already has
        time_available:  One of: "5 days", "20 days", "2 months", "6 months"

    Returns:
        List of roadmap step strings
    """
    state = {
        "role": role,
        "missing_skills": missing_skills,
        "matched_skills": matched_skills,
        "time_available": time_available,
    }

    try:
        result = roadmap_node(state)
        return result.get("roadmap", [])
    except Exception as e:
        return [f"Roadmap generation failed: {e}"]


# ==================== Optional: Interview Questions (user-triggered) ====================

def generate_interview_questions(
    role: str,
    selected_skills: list,
) -> list:
    """
    Generate interview questions for selected skills.
    Does NOT recompute the pipeline — reuses state directly.

    Args:
        role:              Target role name
        selected_skills:   List of skills the user selected for practice

    Returns:
        List of dicts: [{"skill": "...", "question": "..."}]
    """
    state = {
        "role": role,
        "selected_skills": selected_skills,
    }

    try:
        result = interview_node(state)
        return result.get("questions", [])
    except Exception as e:
        return [{"skill": "error", "question": f"Generation failed: {e}"}]

