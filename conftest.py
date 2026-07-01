"""
conftest.py — Session-scoped fixtures for resume scoring tests.

Collects (job_role, candidate_name, ai_score, status, llm_score, semantic_score, keyword_score) tuples across
all parametrized test cases, then writes them to an Excel report
once the entire test session finishes.
"""

import os
import pytest
from datetime import datetime
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

# ──────────────────────────────────────────────────────────────────────
# Configuration — change these to customise output location / naming
# ──────────────────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "test_results")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "resume_scores.xlsx")


# ──────────────────────────────────────────────────────────────────────
# Shared result collector (session-scoped)
# ──────────────────────────────────────────────────────────────────────
class ResultCollector:
    """Thread-safe-ish list wrapper for collecting test results."""

    def __init__(self):
        self.results: list[dict] = []

    def add(
        self,
        job_role: str,
        candidate_name: str,
        ai_score: float | None,
        status: str,
        error_msg: str = "",
        llm_score: float | None = None,
        semantic_score: float | None = None,
        keyword_score: float | None = None,
    ):
        self.results.append({
            "job_role": job_role,
            "candidate_name": candidate_name,
            "ai_score": ai_score,
            "llm_score": llm_score,
            "semantic_score": semantic_score,
            "keyword_score": keyword_score,
            "score_status": status,
            "error_msg": error_msg,
        })


@pytest.fixture(scope="session")
def result_collector():
    """Provides a single ResultCollector instance for the entire session."""
    return ResultCollector()


# ──────────────────────────────────────────────────────────────────────
# Session finaliser — write Excel after all tests complete
# ──────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="session", autouse=True)
def write_excel_report(result_collector):
    """Yield control to the test session, then write the Excel report."""
    # ---- run all tests first ----
    yield

    # ---- build the Excel workbook ----
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    wb = Workbook()
    ws = wb.active
    ws.title = "Resume Scores"

    # — styles —
    header_font = Font(name="Calibri", bold=True, color="FFFFFF", size=12)
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_alignment = Alignment(horizontal="center", vertical="center")
    thin_border = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
    )
    pass_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
    fail_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")

    # — headers —
    headers = ["Job Role", "Candidate Name", "Final Score", "LLM Score", "Semantic Score", "Keyword Score", "Status", "Error"]
    for col_idx, header in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_alignment
        cell.border = thin_border

    # — data rows —
    for row_idx, result in enumerate(result_collector.results, start=2):
        ws.cell(row=row_idx, column=1, value=result["job_role"]).border = thin_border
        ws.cell(row=row_idx, column=2, value=result["candidate_name"]).border = thin_border

        for col_idx, key in enumerate(["ai_score", "llm_score", "semantic_score", "keyword_score"], start=3):
            val = result.get(key)
            score_cell = ws.cell(row=row_idx, column=col_idx, value=val)
            score_cell.border = thin_border
            if val is not None:
                score_cell.number_format = "0.00"

        status_cell = ws.cell(row=row_idx, column=7, value=result["score_status"])
        status_cell.border = thin_border
        status_cell.fill = pass_fill if result["score_status"] == "PASS" else fail_fill

        ws.cell(row=row_idx, column=8, value=result["error_msg"]).border = thin_border

    # — auto-width columns —
    for col in ws.columns:
        max_len = 0
        col_letter = col[0].column_letter
        for cell in col:
            if cell.value:
                max_len = max(max_len, len(str(cell.value)))
        ws.column_dimensions[col_letter].width = max_len + 4

    # — metadata row —
    meta_row = len(result_collector.results) + 3
    ws.cell(row=meta_row, column=1, value=f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    ws.cell(row=meta_row + 1, column=1, value=f"Total resumes processed: {len(result_collector.results)}")

    wb.save(OUTPUT_FILE)
    print(f"\n✅ Excel report saved to: {OUTPUT_FILE}")
