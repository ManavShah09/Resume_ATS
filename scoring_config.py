"""
Centralized scoring configuration.

All weights and embedding settings live here.
To tune the composite score, edit SCORING_WEIGHTS only.
Values do NOT need to sum to 1.0 — they are auto-normalized at runtime.
"""

# ─────────────────────────────────────────────
# Composite scoring weights
# ─────────────────────────────────────────────
SCORING_WEIGHTS = {
    "semantic_similarity": 0.4346,  # ChromaDB cosine similarity
    "keyword_overlap":     0.1097,  # Jaccard token overlap
    "llm_evaluation":      0.4657,  # Weighted LLM per-category score
}

# ─────────────────────────────────────────────
# LLM per-category weights (unchanged from v1)
# Used internally by calculate_llm_score()
# ─────────────────────────────────────────────
LLM_CATEGORY_WEIGHTS = {
    "required_skills":      0.28,
    "job_responsibilities": 0.25,
    "experience":           0.18,
    "leadership":           0.10,
    "domain":               0.08,
    "tools":                0.10,
    "education":            0.01,
    "certifications":       0.00,
}

# ─────────────────────────────────────────────
# ChromaDB settings
# ─────────────────────────────────────────────
CHROMA_PERSIST_DIR = "chroma_db"

# ─────────────────────────────────────────────
# Fields to embed from the normalized JD/resume JSON.
# "all" means every top-level key is used.
# ─────────────────────────────────────────────
EMBEDDING_FIELDS = "all"  # Use all keys from the normalized JSON
