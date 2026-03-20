"""
test_fallback.py — Test fallback and validation

Test 1: Valid resume with fallback mode → successful output
Test 2: Empty resume → error/empty result
Test 3: Keyword fallback extracts skills correctly

Run: uv run python test_fallback.py
"""

from graph import analyze_skill_gap
from nodes import keyword_extract_skills


SAMPLE_RESUME = """
John Doe
Software Developer | Python Enthusiast

Skills: Python, Flask, Docker, PostgreSQL, Git, Redis, REST API
Experience:
- 3 years building REST APIs with Python and Flask
- Worked with PostgreSQL, Redis, Docker
- Deployed services on AWS EC2 and S3
- Used Git, CI/CD pipelines with GitHub Actions
- Basic experience with TensorFlow for a side project

Education:
- B.Tech in Computer Science
"""

SAMPLE_JD = """
We are looking for a Backend Developer with:
- Python and Flask experience
- REST API development
- Docker and Kubernetes
- PostgreSQL and SQL knowledge
- Microservices architecture
- CI/CD pipelines
"""


# ==================== Test 1: Valid resume → successful output ====================

def test_valid_resume_fallback():
    print("=" * 60)
    print("TEST 1: Valid resume + JD (fallback mode) → success")
    print("=" * 60)

    result = analyze_skill_gap(
        resume_text=SAMPLE_RESUME,
        jd_text=SAMPLE_JD,
        use_fallback=True,
    )

    assert result is not None, "Result should not be None"
    assert isinstance(result, dict), "Result should be a dict"
    assert "matched_skills" in result, "Result must have matched_skills"
    assert "missing_skills" in result, "Result must have missing_skills"
    assert "match_percentage" in result, "Result must have match_percentage"
    assert len(result["resume_skills"]) > 0, "Resume skills should not be empty"
    assert len(result["jd_skills"]) > 0, "JD skills should not be empty"
    assert result["match_percentage"] >= 0, "Match % must be >= 0"

    print(f"\n  Role:           {result['role']}")
    print(f"  Resume Skills:  {result['resume_skills']}")
    print(f"  JD Skills:      {result['jd_skills']}")
    print(f"  Matched:        {result['matched_skills']}")
    print(f"  Missing:        {result['missing_skills']}")
    print(f"  Match %:        {result['match_percentage']}%")
    print(f"  Error:          {result['error']}")
    print("\n✅ PASS: Valid resume produces successful output")


# ==================== Test 2: Empty resume → error ====================

def test_empty_resume():
    print("\n" + "=" * 60)
    print("TEST 2: Empty resume → error / empty result")
    print("=" * 60)

    result = analyze_skill_gap(
        resume_text="",
        jd_text=SAMPLE_JD,
        use_fallback=True,
    )

    assert result is not None, "Result should not be None"
    assert len(result["resume_skills"]) == 0, "Resume skills should be empty for blank resume"
    assert result["match_percentage"] == 0.0, "Match % should be 0 for empty resume"

    print(f"\n  Resume Skills:  {result['resume_skills']}")
    print(f"  Match %:        {result['match_percentage']}%")
    print(f"  Error:          {result['error']}")
    print("\n✅ PASS: Empty resume handled correctly (0 skills, 0% match)")


# ==================== Test 3: Keyword extraction works ====================

def test_keyword_extraction():
    print("\n" + "=" * 60)
    print("TEST 3: Keyword fallback extracts skills from text")
    print("=" * 60)

    text = "I know Python, Docker, Flask, and have experience with PostgreSQL and machine learning."
    skills = keyword_extract_skills(text)

    assert "python" in skills, "Should extract 'python'"
    assert "docker" in skills, "Should extract 'docker'"
    assert "flask" in skills, "Should extract 'flask'"
    assert "postgresql" in skills, "Should extract 'postgresql'"
    assert "machine learning" in skills, "Should extract 'machine learning'"

    print(f"\n  Input text: {text}")
    print(f"  Extracted:  {skills}")
    print("\n✅ PASS: Keyword extraction works correctly")


# ==================== Test 4: Valid resume with predefined role ====================

def test_valid_resume_predefined_role():
    print("\n" + "=" * 60)
    print("TEST 4: Valid resume + predefined role (fallback)")
    print("=" * 60)

    result = analyze_skill_gap(
        resume_text=SAMPLE_RESUME,
        role="Backend Developer",
        use_fallback=True,
    )

    assert result is not None
    assert len(result["jd_skills"]) > 0, "JD skills should load from dataset"
    assert result["role"] == "Backend Developer"

    print(f"\n  Role:           {result['role']}")
    print(f"  JD Skills:      {result['jd_skills']}")
    print(f"  Matched:        {result['matched_skills']}")
    print(f"  Missing:        {result['missing_skills']}")
    print(f"  Match %:        {result['match_percentage']}%")
    print("\n✅ PASS: Predefined role + fallback works")


if __name__ == "__main__":
    test_valid_resume_fallback()
    test_empty_resume()
    test_keyword_extraction()
    test_valid_resume_predefined_role()
    print("\n" + "=" * 60)
    print("ALL TESTS PASSED ✅")
    print("=" * 60)
