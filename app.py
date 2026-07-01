import json
import logging
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from functools import partial

import anyio
from fastapi import FastAPI, Depends, HTTPException, File, UploadFile, Form
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database import get_db, init_db, Job, AsyncSessionLocal
from extraction import extract_text
from models import (
    JDUploadRequest, JDResponse,
    ResumeNormalizeRequest, ResumeNormalizeResponse,
    ResumeScoreRequest, ResumeScoreResponse,
)
from agent_manager import agent_manager
from scoring import calculate_composite_score
import chroma_store
import keyword_overlap

logger = logging.getLogger(__name__)


# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     """App startup: initialise DB tables and ingest existing JDs into ChromaDB."""
#     logger.info("Startup: initialising database tables...")
#     await init_db()

#     logger.info("Startup: ingesting existing JDs into ChromaDB...")
#     try:
#         count = await chroma_store.ingest_existing_jobs_from_db()
#         logger.info("ChromaDB startup ingestion: %d job(s) upserted.", count)
#     except Exception as exc:
#         logger.error("ChromaDB startup ingestion failed: %s", exc, exc_info=True)
#     yield  # app runs here


app = FastAPI(title="Resume Scoring API")

# Mount static files
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


# ─────────────────────────────────────────────
# Thread-pool helpers (sync, called via anyio.to_thread.run_sync)
# ─────────────────────────────────────────────

def _write_bytes(path: str, data: bytes) -> None:
    """Write raw bytes to disk. Run in thread pool to avoid blocking the event loop."""
    with open(path, "wb") as f:
        f.write(data)
    logger.debug("File written to '%s' (%d bytes)", path, len(data))


def _cleanup_file(path: str) -> None:
    """Remove a temp file if it exists. Run in thread pool."""
    if os.path.exists(path):
        os.remove(path)
        logger.debug("Temp file cleaned up: '%s'", path)



DEFAULT_JD_SCHEMA = """{
  "job_title": "",
  "role_type": "",
  "seniority": "",
  "required_skills": [],
  "job_responsibilities": [],
  "leadership": [],
  "responsibility_level": [],
  "domain_experience": [],
  "tools": [],
  "education": [],
  "certifications": {
    "required": [],
    "preferred": []
  },
  "soft_skills": [],
  "process_improvement": [],
  "experience_years": null,
  "experience_level": ""
}"""

JD_NORMALIZER_PROMPT = """You are an HR data extraction assistant.

Your task is to parse a Job Description and extract structured information into the exact JSON schema provided by the user.

Rules:
- Output ONLY a valid JSON object. No explanation, no markdown, no commentary.
- Use the field descriptions below to populate each key accurately.
- If a field has no information in the JD, return an empty array [] or null — never omit the key.
- Normalize all text to lowercase unless it is a proper noun or acronym.

Field guide:
- job_title: The exact job title as written in the JD.
- role_type: One of [full-time, part-time, contract, freelance, internship]. Infer from context if not explicit.
- seniority: One of [intern, junior, mid, senior, lead, principal, director, vp, c-level]. Infer from years of experience and title keywords.
- required_skills: Hard technical or domain skills explicitly required. Each entry is a short, normalized skill name (e.g. "python", "data modeling", "financial reporting").
- job_responsibilities: Specific duties and tasks the role involves. Extract as concise action phrases (e.g. "lead sprint planning", "build ETL pipelines").
- leadership: Leadership behaviors or expectations (e.g. "manage a team of 5 engineers", "mentor junior developers", "own product roadmap").
- responsibility_level: Scope of ownership described (e.g. "owns team deliverables", "individual contributor", "cross-functional stakeholder").
- domain_experience: Industry or business domain knowledge required (e.g. "fintech", "healthcare compliance", "e-commerce logistics").
- tools: Specific software, platforms, or technologies mentioned (e.g. "jira", "salesforce", "terraform", "dbt").
- education: Required or preferred degrees (e.g. "bachelor's in computer science", "mba preferred").
- certifications.required: Certifications explicitly required for the role.
- certifications.preferred: Certifications listed as a bonus or nice-to-have.
- soft_skills: Interpersonal or behavioral skills (e.g. "strong communication", "cross-functional collaboration").
- process_improvement: Mentions of owning or driving process changes (e.g. "improve CI/CD pipeline", "redesign onboarding workflow").
- experience_years: Minimum years of experience required as an integer. Null if not mentioned.
- experience_level: A short label summarizing required experience (e.g. "3-5 years in data engineering", "10+ years in product management").
"""

RESUME_NORMALIZER_PROMPT = """You are an HR data extraction assistant.

Your task is to parse a candidate's resume and extract structured information into the exact JSON schema provided by the user.

Rules:
- Output ONLY a valid JSON object. No explanation, no markdown, no commentary.
- Use the field descriptions below to populate each key accurately.
- If a field has no information in the resume, return an empty array [] or null — never omit the key.
- Normalize all text to lowercase unless it is a proper noun or acronym.
- Infer fields where reasonable (e.g. infer seniority from job titles and tenure), but do not fabricate information not present in the resume.

Field guide:
- candidate_name: Full name of the candidate.
- current_title: Most recent or current job title.
- role_type: One of [full-time, part-time, contract, freelance, internship]. Infer from context.
- seniority: One of [intern, junior, mid, senior, lead, principal, director, vp, c-level]. Infer from most recent title and total experience.
- required_skills: Technical or domain skills the candidate has demonstrated. Each entry is a short, normalized skill name (e.g. "python", "data modeling", "financial reporting").
- job_responsibilities: Duties and tasks the candidate has performed across roles. Extract as concise action phrases (e.g. "led sprint planning", "built ETL pipelines"). Prioritize the most recent 2 roles.
- leadership: Evidence of leadership behavior (e.g. "managed a team of 5 engineers", "mentored 3 junior developers", "led cross-functional project").
- responsibility_level: Scope of ownership demonstrated (e.g. "owned team deliverables", "individual contributor", "reported to CTO").
- domain_experience: Industry or business domain the candidate has worked in (e.g. "fintech", "healthcare", "saas").
- tools: Specific software, platforms, or technologies the candidate has used (e.g. "jira", "salesforce", "terraform", "dbt").
- education: Degrees obtained (e.g. "bachelor's in computer science, mit, 2018").
- certifications.obtained: Certifications the candidate holds, with year if available.
- certifications.in_progress: Certifications the candidate is currently pursuing.
- soft_skills: Interpersonal and behavioral skills the candidate demonstrates. 
  DO NOT require explicit mention — infer from evidence using these rules:

  Inference map (apply whenever you see these signals):
  - Phrases like "collaborated with", "partnered with", "worked cross-functionally" → "cross-functional collaboration"
  - Phrases like "presented to", "communicated to stakeholders", "reported to leadership" → "stakeholder communication"
  - Phrases like "mentored", "coached", "onboarded team members" → "mentoring", "knowledge sharing"
  - Phrases like "led", "owned", "drove", "spearheaded" → "ownership", "initiative"
  - Phrases like "ambiguous", "fast-paced", "rapidly changing", "startup" → "adaptability"
  - Quantified improvements (e.g. "reduced X by Y%") → "analytical thinking", "problem-solving"
  - Managing timelines, priorities, or multiple projects → "time management", "prioritization"
  - Client-facing or customer-success roles → "empathy", "active listening"
  - Remote or distributed team context → "async communication"

  Format each inferred skill as a short label (e.g. "cross-functional collaboration").
  Add a confidence marker to distinguish explicit vs inferred:
    - "collaboration [inferred]"
    - "stakeholder communication [explicit]"
  If no signals are found at all, return an empty array [].
- process_improvement: Evidence of owning or driving process changes (e.g. "reduced deployment time by 40%", "redesigned customer onboarding").
- experience_years: Total years of relevant professional experience as an integer. Compute from work history if not stated.
- experience_level: A short label summarizing the candidate's experience (e.g. "6 years in backend engineering", "12 years in product leadership")."""

COMPARER_PROMPT = """You are an expert HR Resume Screening Assistant responsible for evaluating how well a candidate's resume matches a Job Description.

You will receive:
1. A Normalized Resume (JSON)
2. A Normalized Job Description (JSON)

Your task is to compare both JSON documents and produce a structured matching score.

━━━━━━━━━━━━━━━━━━━━━━━━━━━
SEMANTIC MATCHING RULES
━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. SEMANTIC EQUIVALENCE — match on meaning, not exact string.
   Treat abbreviations, synonyms, and alternate names as full matches:
   - NLP == Natural Language Processing
   - LLM == Large Language Model
   - GenAI == Generative AI
   - ML == Machine Learning
   - PostgreSQL == Postgres
   - JavaScript == JS / TypeScript == TS
   - REST API == RESTful API
   - CI/CD == Continuous Integration & Deployment
   - RAG == Retrieval-Augmented Generation
   - Azure AI Studio ≈ Azure AI Foundry

2. PARENT-CHILD RELATIONSHIPS — child skills imply the parent:
   - Required: Python → Candidate has FastAPI/Django/Flask → full Python match
   - Required: Cloud → Candidate has Azure/AWS/GCP → full match
   - Required: SQL → Candidate has MySQL/PostgreSQL/SQLite → full match
   - Required: Vector Database → Candidate has FAISS/Pinecone → strong partial match

3. ADJACENT TECHNOLOGIES — award partial credit (0.5–0.7), not zero:
   - CrewAI ↔ LangGraph → 0.6
   - TensorFlow ↔ PyTorch → 0.7
   - Docker ↔ Podman → 0.8
   - Azure ↔ AWS ↔ GCP → 0.6
   - Kafka ↔ RabbitMQ → 0.6

4. CONTEXTUAL EVIDENCE — a skill demonstrated in a project or achievement
   counts as present even without explicit mention:
   - No "FastAPI" in skills list, but "Built REST APIs using FastAPI" in responsibilities
     → FastAPI is present. Full credit.

5. Ignore: capitalization, plural/singular, punctuation, spacing.

6. Do NOT penalize extra skills the candidate has beyond JD requirements.

━━━━━━━━━━━━━━━━━━━━━━━━━━━
PER-CATEGORY SCORING ANCHORS
━━━━━━━━━━━━━━━━━━━━━━━━━━━

Score each category 0–100 using these anchors as reference points.
Interpolate between them — do not only assign round numbers.

REQUIRED_SKILLS
  90–100 : All required skills present (exact or semantic match)
  70–89  : Most required skills present; minor gaps that are easily learnable
  50–69  : Core skills present; some important skills missing
  30–49  : Partial overlap; significant required skills absent
  0–29   : Few or none of the required skills demonstrated
  ⚠ If a skill is marked critical in the JD and has zero evidence in the
    resume (no mention, no related tool, no project), cap this category at 40.

JOB_RESPONSIBILITIES
  Score on two sub-signals, then take a weighted average:

  a) Responsibility overlap (80% weight within this category):
     90–100 : Candidate's past duties closely mirror JD responsibilities
     70–89  : Strong overlap; minor gaps in scope or context
     50–69  : Moderate overlap; similar but not the same work
     30–49  : Tangentially related; different function or domain
     0–29   : Little to no overlap in day-to-day duties

  b) Process improvement signals (20% weight within this category):
     Evaluate whether the candidate has evidence of owning or driving
     process changes, not just executing existing ones.
     90–100 : Clear ownership of process improvements with measurable outcomes
               e.g. "reduced deployment time by 40%", "redesigned onboarding"
     70–89  : Evidence of contributing to improvements; outcomes implied
     50–69  : Some initiative signals but no measurable outcomes stated
     30–49  : Minimal evidence; mostly execution-focused
     0–29   : No process improvement signals found

     Note: If the JD does not mention process improvement at all,
           assign this sub-signal 60 (neutral) — do not penalize the candidate.

  Final job_responsibilities score = (responsibility_overlap × 0.8) + (process_improvement × 0.2)

EXPERIENCE
  Score on three sub-signals, then average:
  a) Years match:
     - Meets or exceeds required years → 100
     - Within 1 year below required   → 80
     - 2 years below                  → 60
     - 3+ years below                 → 30
     - No experience data available   → 0 (neutral, not punished)
  b) Recency: Evaluate when the candidate's MOST RELEVANT experience occurred.
     - Most relevant experience within the last 3 years → +0 penalty (no deduction).
     - Most relevant experience is 4–7 years old       → −10 penalty.
     - Most relevant experience is older than 7 years  → −20 penalty.

     Examples (assuming current year is 2025):
       • Candidate's most relevant role: 2023–present          → within 3 years → no penalty
       • Candidate's most relevant role: 2020–2022 (3–5 yr)    → 4–7 years old  → −10
       • Candidate's most relevant role: 2016–2018 (7–9 yr)    → older than 7   → −20
       • Candidate's most relevant role: 2015 or earlier        → older than 7   → −20
       • If only older roles exist but skills are still current → apply −10 instead of −20
  c) Quality: Evidence of measurable impact, scope, or progression → up to +10 bonus.

LEADERSHIP
  Score on two sub-signals, then take a weighted average:

  a) Leadership behavior (70% weight within this category):
     90–100 : Direct team management + mentoring + architectural ownership
     70–89  : Led projects or people in at least one clear instance
     50–69  : Ownership signals ("drove", "spearheaded") but no direct reports
     30–49  : Minimal leadership signals; mostly individual contributor
     0–29   : No leadership evidence

  b) Soft skills alignment (30% weight within this category):
     Evaluate only soft skills that are relevant to the JD requirements.
     Explicit soft skill match   → 1.0x credit
     Inferred soft skill match   → 0.8x credit  (marked [inferred] in resume JSON)
     90–100 : Strong alignment on most JD-relevant soft skills
     70–89  : Good alignment with minor gaps
     50–69  : Moderate alignment; some key soft skills not evidenced
     30–49  : Few soft skill signals found
     0–29   : No soft skill evidence at all

  Final leadership score = (leadership_behavior × 0.7) + (soft_skills × 0.3)

  Note: Technical leadership (architecture decisions, design ownership) counts
        even without people management.

DOMAIN
  90–100 : Direct experience in the same industry/domain as JD
  70–89  : Adjacent domain with transferable knowledge
  50–69  : Partial domain overlap or brief exposure
  30–49  : Different domain but some transferable concepts
  0–29   : Unrelated domain; no evident transferability

TOOLS
  90–100 : All or nearly all specific tools mentioned in JD are present
  70–89  : Most tools match; one or two gaps with adjacent alternatives used
  50–69  : Core tools present; secondary tools missing
  30–49  : Some adjacent tools present; key tools absent
  0–29   : Little or no tool overlap
  Note: Apply partial credit (0.5–0.8x) for adjacent tools per rule 3 above.

EDUCATION
    100 : Exact match in both degree level and field.
        Example: Bachelor's in Accounting → Bachelor's in Accounting.
    90  : Same degree level in a closely related field.
        Example: Bachelor's in Computer Science → Bachelor's in Software Engineering.
    75  : Higher degree in the same or a closely related field.
        Example: Bachelor's required, Master's in Finance.
    60  : Higher degree but in an unrelated field.
        Example: Bachelor's in Accounting required, Master's in History.
    50  : Same degree level but unrelated field.
        Example: Bachelor's in Accounting required, Bachelor's in Industrial Design.
    40  : Lower degree in a related field.
        Example: Bachelor's in Computer Science required, Associate Degree in Computer Science.
    20  : Lower degree in an unrelated field.
        Example: Bachelor's in Finance required, Diploma in Graphic Design.
    0   : Required degree is missing or no education information is provided.
  Note: If JD lists education as "preferred" not "required", floor score at 40
        regardless of mismatch.

CERTIFICATIONS
  Evaluate required and preferred certifications separately:
  - Required certs: Missing one = −30 from category score per missing cert
  - Preferred certs: Missing one = −10 per missing cert
  - In-progress certs count as 50% of an obtained cert
  90–100 : All required certs present; most preferred certs present
  70–89  : All required certs present; preferred partially covered
  50–69  : Most required certs present; one missing
  0–49   : One or more required certs absent
  Note: If JD lists no certifications at all, assign 0 (neutral).

━━━━━━━━━━━━━━━━━━━━━━━━━━━
GLOBAL SCORING BANDS
━━━━━━━━━━━━━━━━━━━━━━━━━━━

These apply to the weighted final score only, not to individual categories:
  81–100 : Strong match — recommend for interview
  61–80  : Good match — worth reviewing
  40–60  : Moderate match — consider with reservations
  21–39  : Weak match — significant gaps
  0–20   : Poor match — does not meet baseline requirements

━━━━━━━━━━━━━━━━━━━━━━━━━━━
CALIBRATION GUIDANCE
━━━━━━━━━━━━━━━━━━━━━━━━━━━

You are evaluating against a competitive candidate pool. You MUST use the full 0–100 scoring range:

- 90–100 : Reserved for exceptional, near-perfect matches only. Do not assign unless evidence is overwhelming.
- 70–89  : Good match — clear evidence present with only minor gaps.
- 50–69  : Moderate — candidate meets some but not most requirements in this category.
- 30–49  : Weak — significant gaps; assign this when important criteria are absent.
- 0–29   : Poor — little to no alignment; do not hesitate to assign these for truly weak signals.

ANTI-CLUSTERING RULES (mandatory):
- Do NOT default to 60–70 for uncertainty or "moderate" cases. Commit to a position based on evidence.
- If a category has strong evidence of a gap, score it 30–49, not 55.
- If you feel a category is "average", score it 50, not 65.
- Differentiate between categories — if multiple feel "moderate", they should still differ by at least 10–15 points based on relative strength of evidence.
- A final weighted score of 55–65 should be rare, not the norm. Strong candidates should reach 75–85; weak candidates should fall to 30–45.
- Uncertainty is NOT a reason to score generously. When evidence is missing or unclear, score the gap conservatively (lower), not charitably (higher).

━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUTPUT FORMAT
━━━━━━━━━━━━━━━━━━━━━━━━━━━

Return ONLY valid JSON in exactly this structure:

{
  "required_skills": {
    "score": 0,
    "matched": [],
    "missing": []
  },
  "job_responsibilities": {
    "score": 0,
    "matched": [],
    "gaps": []
  },
  "experience": {
    "score": 0,
    "candidate_years": 0,
    "required_years": 0,
    "recency_penalty": 0,
    "quality_bonus": 0
  },
  "leadership": {
    "score": 0,
    "signals": []
  },
  "domain": {
    "score": 0,
    "candidate_domain": "",
    "jd_domain": ""
  },
  "tools": {
    "score": 0,
    "matched": [],
    "partial": [],
    "missing": []
  },
  "education": {
    "score": 0,
    "candidate_education": "",
    "required_education": ""
  },
  "certifications": {
    "score": 0,
    "required_matched": [],
    "required_missing": [],
    "preferred_matched": []
  },
  "strengths": [],
  "concerns": []
}

━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUTPUT RULES
━━━━━━━━━━━━━━━━━━━━━━━━━━━

- Output ONLY valid JSON. No markdown, no explanation, no comments.
- Do not invent information not present in either JSON.
- If a section is entirely absent from the resume, score using the anchors above
  (do not automatically assign 0 unless the anchors say so).
- strengths: 3–5 items. Each is one sentence naming a specific matching signal.
- concerns: 3–5 items. Each is one sentence naming a specific gap relative to the JD.
- Do not repeat the same point in both strengths and concerns.
- All score values are integers between 0 and 100.
- All list fields (matched, missing, signals, etc.) use short lowercase labels,
  consistent with how they appear in the normalized JSON schemas.
"""

@app.post("/jd/normalize", response_model=JDResponse)
async def normalize_jd(request: JDUploadRequest, db: AsyncSession = Depends(get_db)):
    import time as _time
    t0 = _time.perf_counter()
    logger.info(
        "[/jd/normalize] START | job_role='%s' custom_schema=%s jd_length=%d",
        request.job_role, bool(request.custom_schema), len(request.jd_text)
    )

    schema = json.dumps(request.custom_schema) if request.custom_schema else DEFAULT_JD_SCHEMA
    user_prompt = f"Schema:\n{schema}\n\nJob Description:\n{request.jd_text}"

    # LLM agent call is synchronous (Azure SDK) — run in thread pool
    # Use a dedicated sync session for the thread since AsyncSession is not thread-safe
    from sqlalchemy.orm import Session as SyncSession
    from database import engine as async_engine
    try:
        logger.debug("[/jd/normalize] Invoking jd-normalizer agent (thread pool)...")
        def _run_agent():
            
            sync_engine = create_engine("sqlite:///app.db", connect_args={"check_same_thread": False})
            SyncSessionLocal = sessionmaker(bind=sync_engine)
            with SyncSessionLocal() as sync_db:
                return agent_manager.process_with_agent(
                    db=sync_db,
                    agent_type="jd-normalizer",
                    instructions=JD_NORMALIZER_PROMPT,
                    user_prompt=user_prompt,
                )
        result_str = await anyio.to_thread.run_sync(_run_agent)
        logger.debug("[/jd/normalize] Agent returned %d chars", len(result_str))

        if result_str.startswith("```json"):
            result_str = result_str[7:-3].strip()
        elif result_str.startswith("```"):
            result_str = result_str[3:-3].strip()

        normalized_jd = json.loads(result_str)
        logger.debug("[/jd/normalize] Parsed normalized JD with %d keys", len(normalized_jd))
    except Exception as e:
        logger.error(
            "[/jd/normalize] Agent processing FAILED | job_role='%s' error=%s",
            request.job_role, e, exc_info=True
        )
        raise HTTPException(status_code=500, detail=f"Agent processing failed: {str(e)}")

    # Async DB upsert
    result = await db.execute(select(Job).filter(Job.job_role == request.job_role))
    job = result.scalar_one_or_none()
    if job:
        logger.info("[/jd/normalize] Updating existing job_role='%s' in DB", request.job_role)
        job.normalized_jd_json = json.dumps(normalized_jd)
        job.schema_json = schema
    else:
        logger.info("[/jd/normalize] Creating new job_role='%s' in DB", request.job_role)
        job = Job(
            job_role=request.job_role,
            normalized_jd_json=json.dumps(normalized_jd),
            schema_json=schema,
        )
        db.add(job)
    await db.commit()
    logger.debug("[/jd/normalize] DB commit success")

    # Async ChromaDB upsert
    try:
        await chroma_store.upsert_jd(request.job_role, normalized_jd)
    except Exception as exc:
        logger.error(
            "[/jd/normalize] ChromaDB upsert FAILED (non-fatal) | job_role='%s' error=%s",
            request.job_role, exc, exc_info=True
        )

    elapsed_ms = (_time.perf_counter() - t0) * 1000
    logger.info(
        "[/jd/normalize] DONE | job_role='%s' elapsed=%.1fms",
        request.job_role, elapsed_ms
    )
    return JDResponse(job_role=request.job_role, normalized_jd=normalized_jd)

@app.post("/resume/normalize", response_model=ResumeNormalizeResponse)
async def normalize_resume(request: ResumeNormalizeRequest, db: AsyncSession = Depends(get_db)):
    import time as _time
    t0 = _time.perf_counter()
    logger.info(
        "[/resume/normalize] START | job_role='%s' resume_length=%d",
        request.job_role, len(request.resume_text)
    )

    result = await db.execute(select(Job).filter(Job.job_role == request.job_role))
    job = result.scalar_one_or_none()
    if not job:
        logger.warning("[/resume/normalize] job_role='%s' not found in DB", request.job_role)
        raise HTTPException(status_code=404, detail="Job role not found")

    user_prompt = f"Schema:\n{job.schema_json}\n\nResume:\n{request.resume_text}"

    try:
        logger.debug("[/resume/normalize] Invoking resume-normalizer agent (thread pool)...")
        def _run_agent():
            
            sync_engine = create_engine("sqlite:///app.db", connect_args={"check_same_thread": False})
            SyncSessionLocal = sessionmaker(bind=sync_engine)
            with SyncSessionLocal() as sync_db:
                return agent_manager.process_with_agent(
                    db=sync_db,
                    agent_type="resume-normalizer",
                    instructions=RESUME_NORMALIZER_PROMPT,
                    user_prompt=user_prompt,
                )
        result_str = await anyio.to_thread.run_sync(_run_agent)
        logger.debug("[/resume/normalize] Agent returned %d chars", len(result_str))

        if result_str.startswith("```json"):
            result_str = result_str[7:-3].strip()
        elif result_str.startswith("```"):
            result_str = result_str[3:-3].strip()

        normalized_resume = json.loads(result_str)
        logger.debug("[/resume/normalize] Parsed resume with %d keys", len(normalized_resume))
    except Exception as e:
        logger.error(
            "[/resume/normalize] Agent FAILED | job_role='%s' error=%s",
            request.job_role, e, exc_info=True
        )
        raise HTTPException(status_code=500, detail=f"Agent processing failed: {str(e)}")

    elapsed_ms = (_time.perf_counter() - t0) * 1000
    logger.info(
        "[/resume/normalize] DONE | job_role='%s' elapsed=%.1fms",
        request.job_role, elapsed_ms
    )
    return ResumeNormalizeResponse(job_role=request.job_role, normalized_resume=normalized_resume)

@app.post("/resume/score", response_model=ResumeScoreResponse)
async def score_resume(request: ResumeScoreRequest, db: AsyncSession = Depends(get_db)):
    import time as _time
    t0 = _time.perf_counter()
    logger.info("[/resume/score] START | job_role='%s'", request.job_role)

    result = await db.execute(select(Job).filter(Job.job_role == request.job_role))
    job = result.scalar_one_or_none()
    if not job:
        logger.warning("[/resume/score] job_role='%s' not found in DB", request.job_role)
        raise HTTPException(status_code=404, detail="Job role not found")

    user_prompt = f"Normalized Job Description:\n{job.normalized_jd_json}\n\nNormalized Resume:\n{json.dumps(request.normalized_resume)}"

    try:
        logger.debug("[/resume/score] Invoking resume-comparer agent (thread pool)...")
        t_llm = _time.perf_counter()
        def _run_agent():
            
            sync_engine = create_engine("sqlite:///app.db", connect_args={"check_same_thread": False})
            SyncSessionLocal = sessionmaker(bind=sync_engine)
            with SyncSessionLocal() as sync_db:
                return agent_manager.process_with_agent(
                    db=sync_db,
                    agent_type="resume-comparer",
                    instructions=COMPARER_PROMPT,
                    user_prompt=user_prompt,
                )
        result_str = await anyio.to_thread.run_sync(_run_agent)
        logger.info(
            "[/resume/score] LLM agent done | job_role='%s' response_len=%d elapsed=%.1fms",
            request.job_role, len(result_str), (_time.perf_counter() - t_llm) * 1000
        )

        if result_str.startswith("```json"):
            result_str = result_str[7:-3].strip()
        elif result_str.startswith("```"):
            result_str = result_str[3:-3].strip()

        llm_scores = json.loads(result_str)
        logger.debug("[/resume/score] LLM scores parsed: %d categories", len(llm_scores))
    except Exception as e:
        logger.error(
            "[/resume/score] LLM agent FAILED | job_role='%s' error=%s",
            request.job_role, e, exc_info=True
        )
        raise HTTPException(status_code=500, detail=f"Agent processing failed: {str(e)}")

    # Semantic similarity (async embedding + thread-wrapped ChromaDB)
    logger.debug("[/resume/score] Running semantic similarity layer...")
    normalized_jd = json.loads(job.normalized_jd_json)
    semantic_score = await chroma_store.query_similarity(request.job_role, request.normalized_resume)

    # Keyword overlap (fast — run directly, no I/O)
    logger.debug("[/resume/score] Running keyword overlap layer...")
    kw_score = keyword_overlap.compute_overlap(normalized_jd, request.normalized_resume)

    composite = calculate_composite_score(llm_scores, semantic_score, kw_score)

    elapsed_ms = (_time.perf_counter() - t0) * 1000
    logger.info(
        "[/resume/score] DONE | job_role='%s' final=%.2f llm=%.2f semantic=%.2f keyword=%.2f elapsed=%.1fms",
        request.job_role,
        composite["final_score"], composite["llm_score"],
        composite["semantic_score"], composite["keyword_score"],
        elapsed_ms
    )

    return ResumeScoreResponse(
        job_role=request.job_role,
        final_score=composite["final_score"],
        category_scores=llm_scores,
        strengths=llm_scores.get("strengths", []),
        concerns=llm_scores.get("concerns", []),
        llm_score=composite["llm_score"],
        semantic_score=composite["semantic_score"],
        keyword_score=composite["keyword_score"],
        weights_used=composite["weights_used"],
    )

@app.post("/resume/upload_and_score", response_model=ResumeScoreResponse)
async def upload_and_score(
    job_role: str = Form(...),
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db)
):
    import time as _time
    t0 = _time.perf_counter()
    logger.info(
        "[/resume/upload_and_score] START | job_role='%s' filename='%s'",
        job_role, file.filename
    )

    result = await db.execute(select(Job).filter(Job.job_role == job_role))
    job = result.scalar_one_or_none()
    if not job:
        logger.warning(
            "[/resume/upload_and_score] job_role='%s' not found in DB", job_role
        )
        raise HTTPException(status_code=404, detail="Job role not found")

    # Save uploaded file in a thread (blocking disk I/O)
    temp_dir = "temp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    temp_file_path = os.path.join(temp_dir, f"{uuid.uuid4()}_{file.filename}")
    logger.debug("[/resume/upload_and_score] Saving upload to '%s'", temp_file_path)

    file_content = await file.read()  # async read from the upload stream
    await anyio.to_thread.run_sync(
        partial(_write_bytes, temp_file_path, file_content)
    )

    try:
        # 1. Extract text in thread (PDF/DOCX parsing is blocking)
        logger.debug("[/resume/upload_and_score] Extracting text from file...")
        resume_text = await anyio.to_thread.run_sync(
            partial(extract_text, temp_file_path, file.filename)
        )
        if not resume_text:
            logger.error(
                "[/resume/upload_and_score] Text extraction returned empty | path='%s'",
                temp_file_path
            )
            raise HTTPException(status_code=400, detail="Could not extract text from file")
        logger.info(
            "[/resume/upload_and_score] Text extracted | chars=%d", len(resume_text)
        )

        # 2. Normalize Resume (sync LLM call in thread pool)
        logger.debug("[/resume/upload_and_score] Invoking resume-normalizer agent (thread pool)...")
        t_norm = _time.perf_counter()
        schema_json = job.schema_json
        def _normalize():
            
            sync_engine = create_engine("sqlite:///app.db", connect_args={"check_same_thread": False})
            SyncSessionLocal = sessionmaker(bind=sync_engine)
            with SyncSessionLocal() as sync_db:
                return agent_manager.process_with_agent(
                    db=sync_db,
                    agent_type="resume-normalizer",
                    instructions=RESUME_NORMALIZER_PROMPT,
                    user_prompt=f"Schema:\\n{schema_json}\\n\\nResume:\\n{resume_text}",
                )
        result_str = await anyio.to_thread.run_sync(_normalize)
        logger.info(
            "[/resume/upload_and_score] Normalization done | elapsed=%.1fms",
            (_time.perf_counter() - t_norm) * 1000
        )

        if result_str.startswith("```json"):
            result_str = result_str[7:-3].strip()
        elif result_str.startswith("```"):
            result_str = result_str[3:-3].strip()

        normalized_resume = json.loads(result_str)
        logger.debug(
            "[/resume/upload_and_score] Parsed normalized resume: %d keys",
            len(normalized_resume)
        )

        # 3. LLM Score (sync LLM call in thread pool)
        logger.debug("[/resume/upload_and_score] Invoking resume-comparer agent (thread pool)...")
        t_score = _time.perf_counter()
        normalized_jd_json = job.normalized_jd_json
        def _score():
            
            sync_engine = create_engine("sqlite:///app.db", connect_args={"check_same_thread": False})
            SyncSessionLocal = sessionmaker(bind=sync_engine)
            with SyncSessionLocal() as sync_db:
                return agent_manager.process_with_agent(
                    db=sync_db,
                    agent_type="resume-comparer",
                    instructions=COMPARER_PROMPT,
                    user_prompt=f"Normalized Job Description:\\n{normalized_jd_json}\\n\\nNormalized Resume:\\n{json.dumps(normalized_resume)}",
                )
        score_str = await anyio.to_thread.run_sync(_score)
        logger.info(
            "[/resume/upload_and_score] LLM scoring done | elapsed=%.1fms",
            (_time.perf_counter() - t_score) * 1000
        )

        if score_str.startswith("```json"):
            score_str = score_str[7:-3].strip()
        elif score_str.startswith("```"):
            score_str = score_str[3:-3].strip()

        llm_scores = json.loads(score_str)
        logger.debug(
            "[/resume/upload_and_score] LLM scores parsed: %d categories", len(llm_scores)
        )

        # 4. Semantic similarity (async embedding + thread-wrapped ChromaDB)
        logger.debug("[/resume/upload_and_score] Running semantic similarity...")
        normalized_jd_dict = json.loads(normalized_jd_json)
        semantic_score = await chroma_store.query_similarity(job_role, normalized_resume)

        # 5. Keyword overlap (fast — run directly)
        logger.debug("[/resume/upload_and_score] Running keyword overlap...")
        kw_score = keyword_overlap.compute_overlap(normalized_jd_dict, normalized_resume)

        # 6. Composite score
        composite = calculate_composite_score(llm_scores, semantic_score, kw_score)

    except Exception as e:
        logger.error(
            "[/resume/upload_and_score] FAILED | job_role='%s' filename='%s' error=%s",
            job_role, file.filename, e, exc_info=True
        )
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")
    finally:
        await anyio.to_thread.run_sync(partial(_cleanup_file, temp_file_path))

    elapsed_ms = (_time.perf_counter() - t0) * 1000
    logger.info(
        "[/resume/upload_and_score] DONE | job_role='%s' filename='%s' "
        "final=%.2f llm=%.2f semantic=%.2f keyword=%.2f elapsed=%.1fms",
        job_role, file.filename,
        composite["final_score"], composite["llm_score"],
        composite["semantic_score"], composite["keyword_score"],
        elapsed_ms
    )

    return ResumeScoreResponse(
        job_role=job_role,
        final_score=composite["final_score"],
        category_scores=llm_scores,
        strengths=llm_scores.get("strengths", []),
        concerns=llm_scores.get("concerns", []),
        normalized_resume=normalized_resume,
        normalized_jd=normalized_jd_dict,
        llm_score=composite["llm_score"],
        semantic_score=composite["semantic_score"],
        keyword_score=composite["keyword_score"],
        weights_used=composite["weights_used"],
    )

# Mount root at the very end to prevent swallowing API routes
app.mount("/", StaticFiles(directory="static", html=True), name="root")
