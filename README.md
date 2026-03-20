# 🎯 AI-Powered Skill Gap Analyzer

Analyze the gap between your resume skills and a job description (or predefined role) using LLM-powered extraction with a deterministic keyword fallback.

## Features

- **Resume PDF parsing** — extracts text from uploaded PDFs
- **3 JD input modes** — upload PDF, paste text, or select a predefined role
- **LLM skill extraction** — Gemini 2.5 Flash for skill parsing, Gemini 2.5 Pro for implicit matching
- **Keyword fallback** — when LLM is unavailable or manually toggled, uses `skills.json` for extraction
- **Implicit match explanations** — per-skill dropdown showing which resume skills led to each inference
- **Learning roadmap** — time-bound study plan (hourly/daily/weekly depending on timeframe)
- **Mock interview questions** — role-specific questions for selected skills
- **Re-analyze** — switch roles without re-uploading resume

## Setup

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

## Fallback Mode

Toggle **"⚡ Use keyword-only mode"** on the input form to skip LLM calls entirely.
The system will extract skills by matching keywords from `skills.json` against the text.
This is faster and works offline — useful for demos or when the API key is unavailable.

## Tests

```bash
uv run python test_fallback.py    # Fallback + validation tests
uv run python test_pipeline.py    # Full LLM pipeline tests
```

## File Structure

| File | Purpose |
|------|---------|
| `app.py` | Flask web app — all routes |
| `graph.py` | LangGraph pipeline + public API |
| `nodes.py` | All LangGraph nodes + Pydantic schemas |
| `llm_setup.py` | Safe LLM initialization |
| `pdf_extractor.py` | PDF text extraction |
| `skills.json` | Keyword dataset for fallback extraction |
| `roles_dataset.json` | 10 predefined roles with weighted skills |
| `.env` | API key (not committed) |
| `.env.example` | Template for API key |

## Security

- API key stored in `.env` (never hardcoded)
- `.env.example` provided as template
- No external scraping — all data is local JSON

## Demo Video Link
https://www.awesomescreenshot.com/video/50640234?key=7c6e5b13bc5659a11388d1805111b2da
