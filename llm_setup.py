"""
llm_setup.py — Step 3: Safe LLM Initialization

Creates a Google Gemini LLM instance.
NEVER crashes — returns None if API key is missing or init fails.
"""

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv(override=True)


def create_llm(model="flash"):
    """
    Create a Gemini LLM instance safely.

    Returns:
        ChatGoogleGenerativeAI instance, or None if setup fails.
    """
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        print("WARNING: GOOGLE_API_KEY not set. LLM calls will return fallback values.")
        return None

    try:
        llm = ChatGoogleGenerativeAI(
            model=f"gemini-2.5-{model}",
            google_api_key=google_api_key,
            temperature=0,
        )
        return llm
    except Exception as e:
        print(f"WARNING: LLM init failed: {e}. Using fallback values.")
        return None
