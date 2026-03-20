"""
test_pipeline.py — Step 10: Test Script

Tests the full pipeline with sample resume + JD text.
Run: uv run python test_pipeline.py
"""

from graph import analyze_skill_gap, PREDEFINED_ROLES


# ==================== Sample Data ====================

SAMPLE_RESUME = """
John Doe
Software Developer | Python Enthusiast

Experience:
- 3 years building REST APIs with Python and Flask
- Worked with PostgreSQL, Redis, Docker
- Deployed services on AWS EC2 and S3
- Used Git, CI/CD pipelines with GitHub Actions
- Basic experience with TensorFlow for a side project
- Strong communication and teamwork skills

Education:
- B.Tech in Computer Science
"""

SAMPLE_JD = """
Job Description

Role: AI / ML Engineer

We are looking for an AI/ML Engineer to build production-ready
machine learning pipelines.

Must Have:
- Strong Python programming
- Machine Learning and Deep Learning
- TensorFlow or PyTorch
- Docker and containerization

Good to Have:
- NLP or Computer Vision experience
- Cloud deployment (AWS/GCP)
- MLOps and CI/CD

Responsibilities:
- Build and deploy ML models
- Optimize model performance
- Collaborate with cross-functional teams
"""


def _print_result(result: dict):
    print(f"\n  Role          : {result['role']}")
    print(f"  JD Skills     : {result['jd_skills']}")
    print(f"  Resume Skills : {result['resume_skills']}")
    print(f"  Matched       : {result['matched_skills']}")
    print(f"  Missing       : {result['missing_skills']}")
    print(f"  Match %       : {result['match_percentage']}%")
    if result.get('weighted_match_percentage'):
        print(f"  Weighted %    : {result['weighted_match_percentage']}%")
        print(f"  JD Weights    : {result['jd_weights']}")
    if result.get('error'):
        print(f"  Error         : {result['error']}")


# ==================== Test 1: JD text provided ====================

def test_with_jd():
    print("=" * 60)
    print("TEST 1: Resume + JD text (LLM extracts role + skills)")
    print("=" * 60)
    result = analyze_skill_gap(resume_text=SAMPLE_RESUME, jd_text=SAMPLE_JD)
    _print_result(result)


# ==================== Test 2: Predefined role from dataset ====================

def test_with_predefined_role():
    print("\n" + "=" * 60)
    print("TEST 2: Resume + Predefined role (from roles_dataset.json)")
    print("=" * 60)
    print(f"  Available roles: {list(PREDEFINED_ROLES.keys())}\n")

    result = analyze_skill_gap(resume_text=SAMPLE_RESUME, role="Backend Developer")
    _print_result(result)


# ==================== Test 3: Another predefined role ====================

def test_ai_ml_role():
    print("\n" + "=" * 60)
    print("TEST 3: Resume + AI / ML Engineer (from dataset)")
    print("=" * 60)
    result = analyze_skill_gap(resume_text=SAMPLE_RESUME, role="AI / ML Engineer")
    _print_result(result)


# ==================== Run ====================

if __name__ == "__main__":
    test_with_jd()
    test_with_predefined_role()
    test_ai_ml_role()
