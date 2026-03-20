"""
nodes.py — Steps 4-8: All LangGraph Nodes

Each function is a LangGraph node.
Pattern follows combined_soa.ipynb:
  - Takes state (TypedDict)
  - Calls LLM with structured output (Pydantic)
  - Returns dict of updated state keys
  - Has fallback if LLM fails
"""

from pydantic import BaseModel, Field
from typing import List, Dict
from langchain_core.messages import HumanMessage, SystemMessage

from llm_setup import create_llm

import re
import json
import os


# ==================== Keyword-Based Fallback Extractor ====================

_SKILLS_PATH = os.path.join(os.path.dirname(__file__), "skills.json")

def _load_skills_dataset() -> List[str]:
    """Load the local skills.json keyword dataset."""
    try:
        with open(_SKILLS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [s.lower().strip() for s in data.get("skills", [])]
    except Exception as e:
        print(f"WARNING: Could not load skills.json: {e}")
        return []

_SKILLS_DATASET = _load_skills_dataset()


def keyword_extract_skills(text: str) -> List[str]:
    """
    Fallback: extract skills by matching keywords from skills.json against text.
    No LLM needed. Pure keyword matching.

    Used when:
      - LLM fails (API error, timeout, bad key)
      - Manual fallback flag is enabled
    """
    if not text or not text.strip():
        return []

    text_lower = text.lower()
    found = []
    for skill in _SKILLS_DATASET:
        # Word-boundary match to avoid partial matches (e.g., "r" inside "rest")
        # For single-char skills like "r", "c", require they stand alone
        if len(skill) <= 2:
            pattern = r'\b' + re.escape(skill) + r'\b'
            if re.search(pattern, text_lower):
                found.append(skill)
        else:
            if skill in text_lower:
                found.append(skill)
    # Normalize via SYNONYM_MAP
    normalized = sorted(set(_normalize_one(s) for s in found))
    return normalized


# ==================== Pydantic Schemas ====================
# (same pattern as DomainClassifier in combined_soa.ipynb)

class ImplicitMatchItem(BaseModel):
    """One implicitly matched skill with traceable reasoning."""
    skill: str = Field(
        ...,
        description="The missing skill that was implicitly matched."
    )
    source: str = Field(
        ...,
        description=(
            "Comma-separated resume skill(s) that led to this inference. "
            "Must be actual skills from the resume. E.g. 'opencv, cnn'."
        )
    )
    explanation: str = Field(
        ...,
        description=(
            "1–2 line explanation of WHY this inference is valid. "
            "Must reference the source skills and be specific. "
            "GOOD: 'Your experience with OpenCV and CNNs indicates practical work in computer vision tasks.' "
            "BAD: 'You seem to have strong system design knowledge.'"
        )
    )


class Skillmatcher(BaseModel):
    implicitly_mentioned: List[ImplicitMatchItem] = Field(
        description="""
Missing skills inferred via strict one-step mapping from resume skills.
No chaining or broad assumptions. Same domain only.
Each item must include the source resume skill(s) and a traceable explanation.
Example: aws -> cloud deployment
"""
    )

    explicitly_mentioned: List[str] = Field(
        description="""
Missing skills directly present in resume via aliases/abbreviations.
No inference. Example: ml -> machine learning
"""
    )

class RoleOutput(BaseModel):
    """Step 4: LLM returns just the role name."""
    role: str = Field(..., description="The job role/title extracted from the JD text")


class SkillListOutput(BaseModel):
    """Steps 5 & 6: LLM returns a list of skills."""
    skills: List[str] = Field(..., description="List of extracted skills")


# ==================== Synonym Map ====================

SYNONYM_MAP: Dict[str, str] = {
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "dl": "deep learning",
    "cv": "computer vision",
    "js": "javascript",
    "ts": "typescript",
    "k8s": "kubernetes",
    "tf": "tensorflow",
    # AWS variants -> canonical
    "aws": "amazon web services",
    "aws ec2": "amazon web services",
    "aws s3": "amazon web services",
    "aws (amazon web services)": "amazon web services",
    "amazon web service": "amazon web services",
    # GCP variants
    "gcp": "google cloud platform",
    "google cloud": "google cloud platform",
    # Azure variants
    "azure": "microsoft azure",
    "ms azure": "microsoft azure",
    # CI/CD variants
    "ci/cd": "continuous integration and continuous deployment",
    "ci/cd pipelines": "continuous integration and continuous deployment",
    "continuous integration/continuous deployment": "continuous integration and continuous deployment",
    "ci/cd (continuous integration/continuous deployment)": "continuous integration and continuous deployment",
    "continuous integration": "continuous integration and continuous deployment",
    "continuous delivery": "continuous integration and continuous deployment",
    # other abbreviations
    "dsa": "data structures and algorithms",
    "oop": "object oriented programming",
    "dbms": "database management system",
    "llm": "large language model",
    "genai": "generative ai",
    "gen ai": "generative ai",
    "rag": "retrieval augmented generation",
    "etl": "extract transform load",
    "bi": "business intelligence",
    "crm": "customer relationship management",
    "erp": "enterprise resource planning",
    "pm": "project management",
    "ui": "user interface",
    "ux": "user experience",
    "qa": "quality assurance",
    "vlsi": "very large scale integration",
    "pcb": "printed circuit board",
    "plc": "programmable logic controller",
    "bom": "bill of materials",
    "cad": "computer aided design",
    "seo": "search engine optimization",
    "sem": "search engine marketing",
    "roi": "return on investment",
    "kpi": "key performance indicator",
}


# ==================== NODE 1: JD Role Extraction (Step 4) ====================

def extract_role_node(state: dict) -> dict:
    """
    Extract the job role from JD text.
    If predefined role is already set, skip LLM call.
    Fallback: returns 'General' if LLM fails.
    """
    # If role already provided (from dropdown), skip
    if state.get("role") and state["role"] != "":
        return {}  # no state change needed

    jd_text = state.get("jd_text", "")
    if not jd_text.strip():
        return {"role": "General", "error": "Empty JD text, defaulted to General role"}

    llm = create_llm()
    if llm is None:
        return {"role": "General", "error": "LLM unavailable, defaulting to General role"}

    messages = [
        SystemMessage(content=(
            "You are an HR expert. Extract the exact job role/title from the "
            "given job description. Return ONLY the role name, nothing else. "
            "Examples: 'Backend Developer', 'Sales Executive', 'Hardware Engineer', "
            "'Data Scientist', 'Product Manager'."
        )),
        HumanMessage(content=f"Job Description:\n{jd_text}")
    ]

    structured_llm = llm.with_structured_output(RoleOutput)

    try:
        response = structured_llm.invoke(messages)
        role = response.role.strip()
        return {"role": role if role else "General", "error": ""}
    except Exception as e:
        return {"role": "General", "error": f"Role extraction failed: {e}"}


# ==================== NODE 2: JD Skill Extraction (Step 5) ====================

def extract_jd_skills_node(state: dict) -> dict:
    """
    Extract skills relevant to the role from JD text.
    Cross-domain aware: extracts ALL skill types.
    Fallback: returns empty list if LLM fails.
    """
    jd_text = state.get("jd_text", "")
    role = state.get("role", "General")

    if not jd_text.strip():
        return {"jd_skills_raw": [], "error": ""}

    llm = create_llm()
    if llm is None:
        # FALLBACK: keyword-based extraction from skills.json
        fallback_skills = keyword_extract_skills(jd_text)
        return {"jd_skills_raw": fallback_skills, "error": "LLM unavailable — used keyword fallback for JD skills"}

    messages = [
        SystemMessage(content=(
            "You are an expert HR analyst extracting skills from job descriptions.\n\n"

            "Task:\n"
            "Extract ONLY concrete, role-relevant skills required for the given role.\n\n"

            "Include:\n"
            "- Technical skills (tools, programming languages, frameworks)\n"
            "- Domain-specific skills\n"
            "- Soft/transferable skills ONLY if explicitly required\n\n"

            "STRICT FILTERING RULES:\n"
            "- Ignore vague or generic terms like: 'AI', 'technology', 'tools', 'systems', 'platforms'\n"
            "- Ignore filler phrases and descriptive text\n"
            "- Ignore responsibilities written as sentences\n"
            "- Ignore broad categories unless clearly specified (e.g., 'machine learning' is OK, 'AI' alone is not)\n"
            "- Prefer specific terms over generic ones (e.g., 'PyTorch' over 'deep learning tools')\n\n"

            "NORMALIZATION RULES:\n"
            "- Expand abbreviations (ML → Machine Learning, NLP → Natural Language Processing)\n"
            "- Standardize names (e.g., 'REST APIs' → 'REST API')\n\n"

            "OUTPUT RULES:\n"
            "- Return ONLY a clean Python list of skill names\n"
            "- No explanations\n"
            "- No duplicates\n"
        )),
        HumanMessage(content=f"Role: {role}\n\nJob Description:\n{jd_text}")
    ]

    structured_llm = llm.with_structured_output(SkillListOutput)

    try:
        response = structured_llm.invoke(messages)
        return {"jd_skills_raw": response.skills, "error": ""}
    except Exception as e:
        # FALLBACK: keyword-based extraction on LLM failure
        fallback_skills = keyword_extract_skills(jd_text)
        return {"jd_skills_raw": fallback_skills, "error": f"JD LLM failed, used keyword fallback: {e}"}


# ==================== NODE 3: Resume Skill Extraction (Step 6) ====================

def extract_resume_skills_node(state: dict) -> dict:
    """
    Extract skills from resume text, guided by the target role.
    Cross-domain: includes transferable skills.
    Fallback: returns empty list if LLM fails.
    """
    resume_text = state.get("resume_text", "")
    role = state.get("role", "General")

    if not resume_text.strip():
        return {"resume_skills_raw": [], "error": "Empty resume text"}

    llm = create_llm()
    if llm is None:
        # FALLBACK: keyword-based extraction from skills.json
        fallback_skills = keyword_extract_skills(resume_text)
        return {"resume_skills_raw": fallback_skills, "error": "LLM unavailable — used keyword fallback for resume skills"}

    messages = [
        SystemMessage(content=(
    "You are an expert career analyst.\n\n"

    f"Target Role: {role}\n\n"

    "Task:\n"
    "Extract skills from the resume with focus on relevance and signal strength.\n\n"

    "PRIORITY ORDER:\n"
    "1. Strongly relevant skills for the target role (highest priority)\n"
    "2. Supporting or transferable skills\n"
    "3. Secondary/extracurricular skills (only if clearly meaningful)\n\n"

    "SIGNAL RULE (VERY IMPORTANT):\n"
    "- Extract a skill ONLY if it is clearly demonstrated or emphasized\n"
    "- Skills listed under 'Skills', 'Projects', 'Experience' are strong signals\n"
    "- Do NOT extract skills from vague or generic sentences\n\n"

    "SUPPRESSION RULES:\n"
    "- Suppress vague or meaningless phrases like:\n"
    "  'business needs alignment', 'academic exchange', 'workflow understanding'\n"
    "- Suppress overly generic traits unless explicitly relevant\n"
    "- Suppress redundant variations (merge them into a base skill)\n\n"

    "RELEVANCE RULE:\n"
    "- Prioritize skills useful for the target role\n"
    "- Keep some non-core skills ONLY if they add meaningful context\n"
    "- Do NOT completely ignore extracurricular/domain skills, but keep them minimal\n\n"

    "NORMALIZATION:\n"
    "- Convert to standard names:\n"
    "  'python programming' → 'python'\n"
    "  'deep learning methods and architectures' → 'deep learning'\n"
    "  'natural language processing (nlp)' → 'natural language processing'\n\n"

    "PRECISION:\n"
    "- Prefer fewer high-quality skills over many noisy ones\n"
    "- If unsure whether something is a real skill, EXCLUDE it\n\n"

    "OUTPUT:\n"
    "- Return a clean, deduplicated list of skill names\n"
    "- No explanations"
)),       HumanMessage(content=f"Target Role: {role}\n\nResume:\n{resume_text}")
    ]

    structured_llm = llm.with_structured_output(SkillListOutput)

    try:
        response = structured_llm.invoke(messages)
        return {"resume_skills_raw": response.skills, "error": ""}
    except Exception as e:
        # FALLBACK: keyword-based extraction on LLM failure
        fallback_skills = keyword_extract_skills(resume_text)
        return {"resume_skills_raw": fallback_skills, "error": f"Resume LLM failed, used keyword fallback: {e}"}


# ==================== NODE 4: Normalization (Step 7) ====================

def _normalize_one(skill: str) -> str:
    """
    Normalize a single skill:
    1. Lowercase + trim
    2. Strip parenthetical suffixes e.g. "aws (amazon web services)" -> "aws"
    3. Collapse whitespace
    4. Expand via synonym map
    """
    skill = skill.strip().lower()
    # skill = re.sub(r'\s*\(.*?\)', '', skill)   # strip "(anything in parens)"
    skill = re.sub(r'\s+', ' ', skill).strip()
    return SYNONYM_MAP.get(skill, skill)


def normalize_node(state: dict) -> dict:
    """
    Normalize both JD and resume skill lists.
    Pure deterministic — no LLM, no crash possible.
    """
    jd_raw = state.get("jd_skills_raw", [])
    resume_raw = state.get("resume_skills_raw", [])

    jd_normalized = sorted(set(_normalize_one(s) for s in jd_raw if s.strip()))
    resume_normalized = sorted(set(_normalize_one(s) for s in resume_raw if s.strip()))

    return {
        "jd_skills": jd_normalized,
        "resume_skills": resume_normalized,
        "error": "",
    }



# ==================== NODE 5: Matching (Step 8) ====================

def match_node(state: dict) -> dict:
    """
    Compare resume skills vs JD skills using normalized exact match,
    then use LLM (Skillmatcher) for implicit/explicit fuzzy matching.
    Falls back to pure set-matching if LLM is unavailable.
    """
    jd_skills = set(state.get("jd_skills", []))
    resume_skills = set(state.get("resume_skills", []))

    matched = sorted(jd_skills & resume_skills)
    missing = sorted(jd_skills - resume_skills)

    # Try LLM-based implicit matching; fallback to pure set match if unavailable
    llm = create_llm("pro")
    implicit_dicts = []

    if llm is not None and missing:
        try:
            structured_model = llm.with_structured_output(Skillmatcher)
            k = structured_model.invoke(f"""
You are an expert career analyst, who knows about each skill and tech.
Make sure you know what each skill exactly entails and its relevance to the target role.

Context:
- Target Role: {state.get("role")}
- Missing Skills (from JD): {missing}
- Resume Skills: {resume_skills}

Your task:
Identify which of the missing skills are actually present in the resume:

1. Explicitly:
   - Direct match or clear alias (e.g., "rest apis" -> "rest api")
   - Return as a flat list of skill name strings

2. Implicitly:
   - DONOT Combine skills for inference
   - ONLY allow ONE-STEP logical inference
   - Must be widely accepted in industry
   - Must be directly derived from a specific resume skill
   - match if resume skill is specialised or subset of missing skill
   - For EACH implicit match, you MUST provide:
     * skill: the missing skill being matched
     * source: comma-separated resume skill(s) that led to this (must be real resume skills)
     * explanation: 1-2 line specific reasoning referencing the source skills
       GOOD: "Your experience with OpenCV and CNNs indicates practical work in computer vision tasks."
       BAD: "You seem to have strong system design knowledge."

STRICT RULES:
- DO NOT chain reasoning (no multi-hop inference)
- DO NOT assume general knowledge
- DO NOT over-generalize
- ONLY match skills that belong to the SAME domain as the role
- Explanations must reference actual resume skills — no hallucination

GOOD EXAMPLES:
- "aws" -> "cloud deployment"
- "postgresql" -> "sql"
- "docker" -> "containerization"

BAD EXAMPLES:
- "docker" -> "system design"
- "python" -> "machine learning"
- "aws" -> "devops"  (too broad)

IMPORTANT:
- Only consider skills from the Missing Skills list
- Do not introduce new skills

Now analyze.
""")
            # Extract implicit skill names for set operations
            implicit_skill_names = [item.skill for item in k.implicitly_mentioned]
            matched += (k.explicitly_mentioned + implicit_skill_names)
            missing = sorted(set(missing) - set(k.explicitly_mentioned) - set(implicit_skill_names))

            # Convert ImplicitMatchItem objects to dicts for state serialization
            implicit_dicts = [
                {"skill": item.skill, "source": item.source, "explanation": item.explanation}
                for item in k.implicitly_mentioned
            ]
        except Exception as e:
            print(f"Skillmatcher LLM failed, using pure set match: {e}")

    total = len(jd_skills)
    match_pct = round((len(matched) / total) * 100, 2) if total > 0 else 0.0

    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "match_percentage": match_pct,
        "implicitly_matched_skills": implicit_dicts,
        "summary": "",
        "error": "",
    }


# ==================== Pydantic Schemas for Optional Nodes ====================

class RoadmapItem(BaseModel):
    """A single time-bound block in the learning roadmap."""
    timeframe: str = Field(
        ...,
        description=(
            "Time label for this block. "
            "For 5 days use hours e.g. 'Day 1 · Hours 1–2'. "
            "For 20 days use days e.g. 'Day 3'. "
            "For 2 months use weeks e.g. 'Week 1 (Days 1–7)'. "
            "For 6 months use fortnights/months e.g. 'Month 1–2'."
        )
    )
    title: str = Field(
        ...,
        description="Short, punchy topic heading. No numbering. E.g. 'Docker Fundamentals for ML'."
    )
    description: str = Field(
        ...,
        description=(
            "Detailed breakdown of what to study / do in this block. "
            "Include sub-topics, suggested resources, hands-on exercises. "
            "Use plain sentences — no markdown headers."
        )
    )
    skills_covered: List[str] = Field(
        ...,
        description="Which missing skills this block addresses."
    )


class RoadmapOutput(BaseModel):
    """Structured roadmap output."""
    roadmap: List[RoadmapItem] = Field(
        ...,
        description="Ordered list of time-bound learning blocks."
    )


class InterviewQuestionItem(BaseModel):
    """A single interview question tied to a skill."""
    skill: str = Field(..., description="The skill this question tests")
    question: str = Field(..., description="The interview question")


class InterviewOutput(BaseModel):
    """Structured interview questions output."""
    questions: List[InterviewQuestionItem] = Field(
        ...,
        description="List of interview questions, each linked to a specific skill"
    )


# ==================== NODE 6: Roadmap Generator ====================

def roadmap_node(state: dict) -> dict:
    """
    Generate a structured learning roadmap based on missing skills.
    Triggered ONLY on user action — not part of the main pipeline.

    Input from state:
      - role, missing_skills, matched_skills, time_available

    Returns:
      - roadmap: List[str]
    """
    role = state.get("role", "General")
    missing_skills = state.get("missing_skills", [])
    matched_skills = state.get("matched_skills", [])
    time_available = state.get("time_available", "2 months")

    # Edge case: no missing skills
    if not missing_skills:
        return {
            "roadmap": [
                RoadmapItem(
                    timeframe="Now",
                    title="You're Already Well-Prepared! 🎉",
                    description=(
                        "No critical skill gaps detected for this role. "
                        "Consider deepening expertise in your strongest areas, "
                        "building portfolio projects, or staying updated with the latest industry trends."
                    ),
                    skills_covered=[],
                )
            ],
            "error": "",
        }

    llm = create_llm()
    if llm is None:
        return {
            "roadmap": [
                RoadmapItem(
                    timeframe="—",
                    title="LLM Unavailable",
                    description="Cannot generate roadmap — API key not configured.",
                    skills_covered=[],
                )
            ],
            "error": "LLM unavailable",
        }

    structured_llm = llm.with_structured_output(RoadmapOutput)

    messages = [
        SystemMessage(content=(
            "You are an expert career coach and learning strategist.\n\n"
            "Generate a structured, time-bound learning roadmap as a list of blocks.\n\n"
            "SCALE THE GRANULARITY BASED ON TIME AVAILABLE:\n"
            "  • 5 days  → hourly schedule: use timeframes like 'Day 1 · Hours 1–2', 'Day 1 · Hours 3–5', etc.\n"
            "             Cover the top 3 most critical missing skills only.\n"
            "  • 20 days → daily schedule: use timeframes like 'Day 1', 'Days 2–3', etc.\n"
            "             Cover all missing skills with focused daily goals.\n"
            "  • 2 months → weekly schedule: use timeframes like 'Week 1 (Days 1–7)', 'Week 2 (Days 8–14)', …, 'Week 8 (Days 50–56)'.\n"
            "             Cover all missing skills thoroughly with projects.\n"
            "  • 6 months → fortnightly/monthly: use timeframes like 'Month 1', 'Month 2–3', etc.\n"
            "             Include deep mastery, portfolio projects, and interview prep.\n\n"
            "RULES FOR EACH BLOCK:\n"
            "  - 'timeframe': exact time label as described above\n"
            "  - 'title': short, vivid topic heading (no numbering, no 'Step N:', no colon at end)\n"
            "  - 'description': detailed breakdown — sub-topics, recommended resources, hands-on tasks\n"
            "  - 'skills_covered': list of missing skills this block addresses\n\n"
            "GENERAL:\n"
            "  - Prioritize high-impact skills for the role first\n"
            "  - Build on the learner's existing skills as stepping stones\n"
            "  - Start from fundamentals if the person is switching careers\n"
            "  - No extra explanation outside the structured output"
        )),
        HumanMessage(content=(
            f"Role: {role}\n"
            f"Time Available: {time_available}\n"
            f"Missing Skills: {missing_skills}\n"
            f"Existing Skills (leverage these): {matched_skills}"
        )),
    ]

    try:
        response = structured_llm.invoke(messages)
        return {"roadmap": response.roadmap, "error": ""}
    except Exception as e:
        return {"roadmap": [f"Roadmap generation failed: {e}"], "error": str(e)}


# ==================== NODE 7: Interview Question Generator ====================

def interview_node(state: dict) -> dict:
    """
    Generate role-specific interview questions for selected skills.
    Triggered ONLY on user action — not part of the main pipeline.

    Input from state:
      - role, selected_skills

    Returns:
      - questions: List[{skill, question}]
    """
    role = state.get("role", "General")
    selected_skills = state.get("selected_skills", [])

    if not selected_skills:
        return {"questions": [], "error": "No skills selected for interview questions."}

    llm = create_llm()
    if llm is None:
        return {"questions": [], "error": "LLM unavailable"}

    structured_llm = llm.with_structured_output(InterviewOutput)

    messages = [
        SystemMessage(content=(
            "You are an expert technical interviewer.\n\n"
            f"Role: {role}\n\n"
            "Generate interview questions for each selected skill.\n\n"
            "RULES:\n"
            "- 2 questions per skill (1 conceptual, 1 practical)\n"
            "- Questions MUST be specific to the role context\n"
            "- Avoid generic questions like 'What is X?'\n"
            "- Good: 'How would you use X to solve Y in a Z context?'\n"
            "- Mix difficulty: some intermediate, some advanced\n\n"
            "OUTPUT:\n"
            "- Return a list of {skill, question} objects\n"
            "- No extra explanation"
        )),
        HumanMessage(content=(
            f"Role: {role}\n"
            f"Skills to test: {selected_skills}"
        )),
    ]

    try:
        response = structured_llm.invoke(messages)
        return {
            "questions": [{"skill": q.skill, "question": q.question} for q in response.questions],
            "error": "",
        }
    except Exception as e:
        return {"questions": [], "error": f"Interview question generation failed: {e}"}
