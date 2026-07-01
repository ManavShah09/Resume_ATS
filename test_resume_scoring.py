"""
test_resume_scoring.py — Parametrized resume scoring tests.

Scans a configurable base folder for subfolders (each = a job role).
For every resume file found inside a subfolder, calls the
/resume/upload_and_score API, validates the response, and logs the
result so that the session-level fixture can write it to Excel.

╔════════════════════════════════════════════════════════════════════╗
║  HOW TO CUSTOMISE                                                 ║
║                                                                   ║
║  • Change BASE_FOLDER to point to any folder whose subfolders     ║
║    are named after job roles and contain resume PDFs.              ║
║  • Change API_URL if the server runs on a different host/port.    ║
╚════════════════════════════════════════════════════════════════════╝
"""

import os
import pathlib
import pytest
import requests

# ──────────────────────────────────────────────────────────────────────
# ⚙️  CONFIGURATION — update these as needed
# ──────────────────────────────────────────────────────────────────────
BASE_FOLDER = r"C:\Users\MarkShah\Desktop\Mini Drive\Tasks\Task-6-Create-Algorithm-to-Score-Resume\test_cases\On Hold"
API_URL = "http://localhost:8000/resume/upload_and_score"
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc"}


# ──────────────────────────────────────────────────────────────────────
# Helper — discover all (job_role, resume_path) pairs
# ──────────────────────────────────────────────────────────────────────
def discover_resumes(base_folder: str) -> list[tuple[str, str]]:
    """
    Walk through *base_folder*.  Each immediate subdirectory name is
    treated as the **job_role**.  Every file inside that subdirectory
    whose extension is in SUPPORTED_EXTENSIONS becomes a test case.

    Returns a list of (job_role, absolute_file_path) tuples.
    """
    pairs: list[tuple[str, str]] = []
    base = pathlib.Path(base_folder)

    if not base.exists():
        raise FileNotFoundError(f"Base folder not found: {base_folder}")

    for role_dir in sorted(base.iterdir()):
        if not role_dir.is_dir():
            continue
        job_role = role_dir.name
        for resume_file in sorted(role_dir.iterdir()):
            if resume_file.is_file() and resume_file.suffix.lower() in SUPPORTED_EXTENSIONS:
                pairs.append((job_role, str(resume_file)))

    if not pairs:
        raise RuntimeError(f"No resume files found in: {base_folder}")

    return pairs


# ──────────────────────────────────────────────────────────────────────
# Build parametrize list at module-load time
# ──────────────────────────────────────────────────────────────────────
def _build_test_ids(pairs: list[tuple[str, str]]) -> list[str]:
    """Readable test IDs like  'AI Engineer / Abhinav Sharma 3'."""
    ids = []
    for role, fpath in pairs:
        fname = pathlib.Path(fpath).stem  # filename without extension
        ids.append(f"{role} / {fname}")
    return ids


_resume_pairs = discover_resumes(BASE_FOLDER)
_test_ids = _build_test_ids(_resume_pairs)


# ──────────────────────────────────────────────────────────────────────
# Helper — derive candidate name from filename
# ──────────────────────────────────────────────────────────────────────
def candidate_name_from_file(filepath: str) -> str:
    """
    Strip the extension and return the stem as the candidate name.
    E.g.  'Abhinav Sharma 3.pdf'  →  'Abhinav Sharma 3'
    """
    return pathlib.Path(filepath).stem


# ──────────────────────────────────────────────────────────────────────
# THE TEST
# ──────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "job_role, resume_path",
    _resume_pairs,
    ids=_test_ids,
)
def test_resume_scoring(job_role: str, resume_path: str, result_collector):
    """
    Upload a single resume to the scoring API and validate the response.

    Steps
    -----
    1. POST the resume file + job_role to the API.
    2. Assert HTTP 200.
    3. Assert the response JSON contains `final_score`, `llm_score`, `semantic_score`, and `keyword_score`.
    4. Record the result for the Excel report.
    """
    candidate = candidate_name_from_file(resume_path)

    try:
        with open(resume_path, "rb") as f:
            files = {"file": (os.path.basename(resume_path), f, "application/pdf")}
            data = {"job_role": job_role}

            response = requests.post(API_URL, data=data, files=files, timeout=120)

        # ── Validate response ──
        assert response.status_code == 200, (
            f"API returned {response.status_code} for {candidate} ({job_role}): {response.text}"
        )

        body = response.json()

        for field in ("final_score", "llm_score", "semantic_score", "keyword_score"):
            assert field in body, (
                f"Response missing '{field}' for {candidate} ({job_role})"
            )

        ai_score = round(float(body["final_score"]), 2) if body.get("final_score") is not None else None
        llm_score = round(float(body["llm_score"]), 2) if body.get("llm_score") is not None else None
        semantic_score = round(float(body["semantic_score"]), 2) if body.get("semantic_score") is not None else None
        keyword_score = round(float(body["keyword_score"]), 2) if body.get("keyword_score") is not None else None

        # ── Record success ──
        result_collector.add(
            job_role=job_role,
            candidate_name=candidate,
            ai_score=ai_score,
            llm_score=llm_score,
            semantic_score=semantic_score,
            keyword_score=keyword_score,
            status="PASS",
        )

        print(
            f"  ✅ {job_role} / {candidate} → Final Score: {ai_score} | "
            f"LLM: {llm_score} | Semantic: {semantic_score} | Keyword: {keyword_score}"
        )

    except Exception as exc:
        # ── Record failure (but still let pytest report it) ──
        result_collector.add(
            job_role=job_role,
            candidate_name=candidate,
            ai_score=None,
            llm_score=None,
            semantic_score=None,
            keyword_score=None,
            status="FAIL",
            error_msg=str(exc),
        )
        raise  # re-raise so pytest marks this test as failed
