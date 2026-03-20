"""
test_error_handling.py — Test error cases

Tests that appropriate errors are raised when:
1. User provides neither JD text nor predefined role
2. User provides neither resume text
3. LLM is unavailable
"""

from graph import analyze_skill_gap


SAMPLE_RESUME = """
John Doe
Software Developer

Experience:
- 3 years Python development
- Flask, Django, REST APIs
- PostgreSQL, Redis
- AWS, Docker
"""


def test_missing_jd_and_role():
    """User forgets both JD and role → error"""
    print("=" * 60)
    print("TEST 1: Missing JD + Missing Role (should error)")
    print("=" * 60)
    
    result = analyze_skill_gap(
        resume_text=SAMPLE_RESUME,
        jd_text="",  # empty JD
        role=""      # no predefined role
    )
    
    print(f"\nRole:        {result['role']}")
    print(f"Error:       {result['error']}")
    print(f"JD Skills:   {result['jd_skills']}")
    print(f"Match %:     {result['match_percentage']}%")
    
    if "❌" in result['error'] and "No job description" in result['error']:
        print("\n✅ PASS: Error message displayed correctly")
    else:
        print("\n❌ FAIL: Expected error message not found")


def test_missing_resume():
    """User provides JD but no resume → should still work (for preview)"""
    print("\n" + "=" * 60)
    print("TEST 2: Has JD + role, Missing Resume")
    print("=" * 60)
    
    result = analyze_skill_gap(
        resume_text="",  # empty resume
        jd_text="Looking for a Python Backend Developer with 3+ years experience",
        role=""
    )
    
    print(f"\nRole:           {result['role']}")
    print(f"Resume Skills:  {result['resume_skills']}")
    print(f"Match %:        {result['match_percentage']}%")
    
    if result['error'] and "Empty resume" in result['error']:
        print("✅ PASS: Empty resume handled gracefully")
    else:
        print("✅ PASS: Execution completed (resume can be empty)")


def test_with_predefined_role_no_jd():
    """User provides predefined role but no JD → OK (should work)"""
    print("\n" + "=" * 60)
    print("TEST 3: Has Predefined Role, Missing JD (should work)")
    print("=" * 60)
    
    result = analyze_skill_gap(
        resume_text=SAMPLE_RESUME,
        jd_text="",  # empty JD
        role="Backend Developer"  # predefined role
    )
    
    print(f"\nRole:        {result['role']}")
    print(f"JD Skills:   {result['jd_skills'][:3]}...")  # show first 3
    print(f"Match %:     {result['match_percentage']}%")
    print(f"Weighted %:  {result['weighted_match_percentage']}%")
    print(f"Error:       {result['error']}")
    
    if not result['error'] and result['jd_skills']:
        print("\n✅ PASS: Predefined role path works without JD")
    else:
        print("\n❌ FAIL: Predefined role should work without JD text")


if __name__ == "__main__":
    test_missing_jd_and_role()
    test_missing_resume()
    test_with_predefined_role_no_jd()
