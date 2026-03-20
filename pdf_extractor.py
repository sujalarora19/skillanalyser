"""
pdf_extractor.py — Step 2: PDF Text Extraction

Extracts text from PDF files and cleans it.
Handles: empty PDFs, unreadable files, image-based PDFs.
"""

import re
from PyPDF2 import PdfReader


def extract_text_from_pdf(file_stream) -> str:
    """
    Extract and clean text from a PDF file.

    Args:
        file_stream: File path (str) or file-like object

    Returns:
        Cleaned text string

    Raises:
        ValueError: If PDF is empty, unreadable, or image-based
    """
    try:
        reader = PdfReader(file_stream)
    except Exception as e:
        raise ValueError(f"Could not read PDF: {e}")

    if len(reader.pages) == 0:
        raise ValueError("PDF has no pages.")

    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)

    raw_text = "\n".join(text_parts)

    if not raw_text.strip():
        raise ValueError("No text extracted. PDF may be image-based.")

    return _clean_text(raw_text)


def _clean_text(text: str) -> str:
    """Lowercase, collapse whitespace, remove non-printable chars."""
    text = text.lower()
    text = re.sub(r'[^\x20-\x7E\n]', ' ', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()
