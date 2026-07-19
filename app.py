#!/usr/bin/env python3
"""
app.py — FastAPI backend for the resume-tailoring tool.

Serves the frontend (index.html) and exposes POST /api/tailor which takes:
  - JD as pasted plain text, OR an uploaded PDF file
  - Resume as pasted LaTeX text
  - (optional) model name
and returns the tailored LaTeX as JSON.

Setup:
    pip install fastapi uvicorn python-multipart google-generativeai pypdf
    export GEMINI_API_KEY="your-key-here"

Run:
    uvicorn app:app --reload --port 8000
Then open http://127.0.0.1:8000
"""

import io
import os
import re
from pathlib import Path

from fastapi import FastAPI, Form, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

app = FastAPI(title="Resume Tailor")

INDEX_HTML_PATH = Path(__file__).parent / "index.html"


# ---------------------------------------------------------------------------
# JD extraction
# ---------------------------------------------------------------------------

def extract_pdf_text(file_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise HTTPException(500, "Server missing dependency 'pypdf'. Run: pip install pypdf")

    reader = PdfReader(io.BytesIO(file_bytes))
    text = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    if not text:
        raise HTTPException(
            400, "Could not extract text from that PDF (it may be scanned/image-based)."
        )
    return text


# ---------------------------------------------------------------------------
# Prompt + Gemini call (same logic as the CLI script)
# ---------------------------------------------------------------------------

def build_prompt(jd_text: str, resume_tex: str) -> str:
    return f"""You are an expert technical resume writer and LaTeX editor. You will tailor a
candidate's LaTeX resume to a specific job description (JD).

STRICT RULES — follow these exactly:

1. DO NOT invent, remove, or change the facts of any project or work experience entry
   (company names, job titles, dates, degrees, or what was actually built/done).
   Project identities and their core substance must stay the same.
2. You MAY rewrite the *phrasing* of bullet points under existing projects/experience to
   foreground relevant skills and keywords from the JD — as long as the underlying claim
   stays true to what was already written. Do not fabricate metrics, outcomes, or tools
   that aren't already implied by the original text.
3. You MAY rewrite the professional summary/objective section to align with the JD.
4. You MAY add closely-related skills or keywords to the Skills section ONLY if they are
   plausible near-synonyms or standard companion technologies of skills already present
   in the resume. Do not add unrelated or unsubstantiated skills.
5. DO NOT add new projects, new jobs, new degrees, or new bullet points describing work
   that never happened.
6. Preserve the original LaTeX document structure, packages, custom commands, and overall
   formatting/style. Only change text content, not the LaTeX template/layout, unless a
   trivial change is required to fit edited text.
7. Output ONLY the complete, compilable LaTeX code for the tailored resume. No markdown
   code fences, no explanations, no commentary before or after — just the raw .tex content
   starting from the first line of the document (e.g. \\documentclass...).

--- JOB DESCRIPTION ---
{jd_text}

--- ORIGINAL RESUME (LaTeX) ---
{resume_tex}

Now produce the complete tailored LaTeX resume following the rules above.
"""


def strip_markdown_fences(text: str) -> str:
    text = text.strip()
    fence_pattern = r"^```(?:latex|tex)?\s*\n(.*)\n```$"
    match = re.match(fence_pattern, text, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def call_gemini(prompt: str, model_name: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            500,
            "GEMINI_API_KEY is not set on the server. "
            "Set it with: export GEMINI_API_KEY='your-key-here'",
        )

    try:
        import google.generativeai as genai
    except ImportError:
        raise HTTPException(
            500, "Server missing dependency 'google-generativeai'. "
            "Run: pip install google-generativeai"
        )

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)

    try:
        response = model.generate_content(prompt)
    except Exception as exc:  # surface Gemini/network errors to the client
        raise HTTPException(502, f"Gemini request failed: {exc}")

    if not getattr(response, "text", None):
        raise HTTPException(502, "Gemini returned an empty response. Try again.")

    return response.text


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def serve_index():
    if not INDEX_HTML_PATH.exists():
        raise HTTPException(404, "index.html not found next to app.py")
    return INDEX_HTML_PATH.read_text(encoding="utf-8")


@app.post("/api/tailor")
async def tailor_resume(
    resume_tex: str = Form(..., description="Pasted LaTeX resume source"),
    jd_text: str = Form("", description="Pasted job description text"),
    jd_pdf: UploadFile | None = File(None, description="Optional JD PDF upload"),
    model: str = Form("gemini-2.0-flash"),
):
    if not resume_tex.strip():
        raise HTTPException(400, "Resume LaTeX text is empty.")

    if jd_pdf is not None and jd_pdf.filename:
        pdf_bytes = await jd_pdf.read()
        jd_final_text = extract_pdf_text(pdf_bytes)
    elif jd_text.strip():
        jd_final_text = jd_text.strip()
    else:
        raise HTTPException(400, "Provide a job description as pasted text or a PDF upload.")

    prompt = build_prompt(jd_final_text, resume_tex)
    raw_output = call_gemini(prompt, model)
    tailored_tex = strip_markdown_fences(raw_output)

    return JSONResponse({"tailored_tex": tailored_tex})
