# Skill Gap Analyzer

Analyze the gap between your resume skills and a job description (or predefined role) using LLM-powered extraction with a deterministic keyword fallback.

---

## Candidate Info

| Field | Details |
|-------|---------|
| **Candidate Name** | Sujal Arora |
| **Scenario Chosen** | Skill Gap Analyzer — Resume ↔ JD matching with LLM + keyword hybrid approach |
| **Estimated Time Spent** | ~5 hours |

---

## Quick Start

### Prerequisites

- **Python 3.11+**
- **uv** package manager ([install guide](https://docs.astral.sh/uv/getting-started/installation/))
- **Google API Key** for Gemini 2.5 (optional — app works without it via keyword fallback)

### Run Commands

```bash
# 1. Install dependencies
uv sync

# 2. Configure API key
cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY

# 3. Run the web app
uv run python app.py
# Open http://localhost:5000
```

### Test Commands

```bash
uv run python test_fallback.py        # Fallback + validation tests (4 tests, no API key needed)
uv run python test_pipeline.py        # Full LLM pipeline tests (requires API key)
uv run python test_error_handling.py   # Error handling edge cases
```

---

## AI Disclosure

| Question | Answer |
|----------|--------|
| **Did you use an AI assistant?** | Yes — GitHub Copilot (in VS Code) |
| **How did you verify suggestions?** | Every generated function was tested via `test_fallback.py` and `test_pipeline.py`. LLM prompts were iterated by inspecting actual structured output against edge-case resumes (cross-domain, sparse resumes, abbreviation-heavy JDs). CSS/HTML changes were verified visually in the browser after each edit. |
| **Example of a suggestion you rejected or changed** | Copilot initially suggested chaining multi-hop inference in the implicit matcher (e.g., `python → ml → data science`). I rejected this and enforced strict one-step inference rules in the `Skillmatcher` prompt with explicit good/bad examples, because multi-hop leads to hallucinated matches that erode user trust. |

---

## Features

- **Resume PDF parsing** — extracts text from uploaded PDFs via PyPDF2
- **3 JD input modes** — upload PDF, paste text, or select from 10 predefined roles
- **LLM skill extraction** — Gemini 2.5 Flash for skill parsing, Gemini 2.5 Pro for implicit matching
- **Keyword fallback** — when LLM is unavailable or manually toggled, uses `skills.json` (100+ skills) for extraction
- **Hybrid matching** — deterministic set intersection + synonym normalization + LLM one-step implicit matching
- **Implicit match explanations** — per-skill dropdown showing source resume skills + explanation
- **Weighted scoring** — predefined roles have per-skill importance weights (not all skills are equal)
- **Learning roadmap** — time-bound study plan (hourly/daily/weekly/monthly depending on timeframe)
- **Mock interview questions** — role-specific questions for user-selected skills
- **Re-analyze** — switch roles without re-uploading resume
- **Input validation** — resume required, JD-or-role required, clear error messages
- **Graceful degradation** — every LLM call has try/except with keyword fallback; app never crashes

---

## Tradeoffs & Prioritization

### What did you cut to stay within the 4–6 hour limit?

- **No database / user accounts** — all state is in-memory per request; no persistence layer
- **No answer evaluation for interview questions** — questions are generated but there's no AI-graded answer submission flow
- **No real-time progress tracking on roadmap** — roadmap is generated once, no "mark as done" checkboxes
- **No PDF export** — results are HTML-only, no downloadable report
- **Minimal frontend framework** — plain HTML/CSS/JS with Jinja2 templates instead of React/Vue (faster to build, sufficient for the scope)

### What would you build next if you had more time?

- **Personalized roadmaps** — tailor based on learning pace, preferred style (video/text/project-based), and integrate real course links (Coursera, YouTube)
- **Full interview prep platform** — answer submission with AI evaluation, most-asked questions by company, timed mock interviews
- **Progress tracking** — user accounts, save analyses, track skill development over time
- **Subscription model** — Free tier (keyword-only), Pro tier (LLM matching + roadmap + interview), Enterprise tier (bulk resume screening for HR)
- **Analytics dashboard** — industry-level insights ("Most in-demand skills for Data Science in 2026")

### Known Limitations

- **PDF quality dependency** — scanned/image-based PDFs won't extract text (PyPDF2 doesn't do OCR)
- **LLM cost** — each full analysis makes 3–5 Gemini API calls; no caching layer yet
- **Synonym map is manual** — 40+ entries cover common cases but new abbreviations require manual addition
- **Single-language** — English only for skill extraction and matching
- **No concurrent users** — Flask dev server; production would need Gunicorn + proper deployment

---

## System Architecture

```
                          ┌──────────────┐
                          │   S T A R T  │
                          └──────┬───────┘
                                 │
                          ┌──────▼───────┐
                          │ Extract Role │  ← LLM or predefined
                          └──────┬───────┘
                                 │
                     ┌───────────┴───────────┐
                     │       PARALLEL        │
              ┌──────▼───────┐       ┌───────▼──────┐
              │ Extract JD   │       │Extract Resume│
              │   Skills     │       │   Skills     │
              └──────┬───────┘       └───────┬──────┘
                     └───────────┬───────────┘
                                 │
                          ┌──────▼───────┐
                          │  Normalize   │  ← synonym map + dedup
                          └──────┬───────┘
                                 │
                          ┌──────▼───────┐
                          │    Match     │  ← set intersection + LLM implicit
                          └──────┬───────┘
                                 │
                     ┌───────────┴───────────┐
                     │      ON-DEMAND        │
              ┌──────▼───────┐       ┌───────▼──────┐
              │   Roadmap    │       │  Interview   │
              │  Generator   │       │  Questions   │
              └──────────────┘       └──────────────┘
```

---

## File Structure

| File | Purpose |
|------|---------|
| `app.py` | Flask web app — 6 routes (index, analyze, reanalyze, roadmap, interview, error handlers) |
| `graph.py` | LangGraph `StateGraph` pipeline + public API (`analyze_skill_gap`, `generate_roadmap`, `generate_interview_questions`) |
| `nodes.py` | 7 LangGraph nodes + 6 Pydantic schemas + synonym map + keyword fallback extractor |
| `llm_setup.py` | Safe Gemini LLM initialization (returns `None` on failure, never crashes) |
| `pdf_extractor.py` | PyPDF2 text extraction from uploaded PDFs |
| `skills.json` | 100+ curated skill keywords for fallback extraction |
| `roles_dataset.json` | 10 predefined roles with per-skill importance weights |
| `.env` | API key (gitignored, never committed) |
| `.env.example` | Template for API key setup |
| `test_fallback.py` | 4 fallback + validation tests (no API key needed) |
| `test_pipeline.py` | Full LLM pipeline integration tests |
| `test_error_handling.py` | Error handling edge case tests |
| `SampleInputs/` | Sample resume PDFs and JD text for quick testing |

### SampleInputs/

| File | Description |
|------|-------------|
| `anonymized_resume.pdf` | Anonymized single-page resume for quick tests |
| `anonymized_resume_full.pdf` | Anonymized multi-page resume with detailed experience |
| `sample_jd.txt` | Sample job description text (paste into the JD text tab) |

---

## Security

- API key stored in `.env` (never hardcoded, gitignored)
- `.env.example` provided as setup template
- No external scraping — all data is local JSON files
- File upload capped at 16MB (`MAX_CONTENT_LENGTH`)


## [Demo Video Link  ](https://drive.google.com/file/d/1iwvNYUz-uVfsWR4RY98m5u3vo8fsV6H9/view?usp=sharing)

