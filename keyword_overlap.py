"""
keyword_overlap.py

Computes a Jaccard-based keyword overlap score between two normalized JSONs.
Uses NLTK English stopwords for noise filtering.
Score is returned in the range 0–100.
"""

import logging
import re
from typing import Any, Dict

import nltk
from nltk.corpus import stopwords

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Bootstrap NLTK stopwords (download once; SSL-safe fallback)
# ─────────────────────────────────────────────────────────────

def _load_stopwords() -> frozenset:
    """
    Load NLTK English stopwords.
    Falls back to a small built-in set if the corpus is unavailable.
    """
    try:
        sw = frozenset(stopwords.words("english"))
        logger.debug("NLTK stopwords loaded: %d words", len(sw))
        return sw
    except LookupError:
        logger.warning(
            "NLTK 'stopwords' corpus not found — attempting download."
        )
        try:
            import ssl
            try:
                _orig = ssl._create_default_https_context
                ssl._create_default_https_context = ssl._create_unverified_context
            except AttributeError:
                _orig = None

            nltk.download("stopwords", quiet=True)

            if _orig is not None:
                ssl._create_default_https_context = _orig

            sw = frozenset(stopwords.words("english"))
            logger.info("NLTK stopwords downloaded and loaded: %d words", len(sw))
            return sw
        except Exception as exc:
            logger.error(
                "NLTK stopwords download failed (%s). Using minimal fallback.", exc
            )
            _FALLBACK = frozenset({
                "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
                "for", "of", "with", "by", "from", "is", "are", "was", "were",
                "be", "been", "being", "have", "has", "had", "do", "does",
                "did", "will", "would", "could", "should", "may", "might",
                "it", "its", "this", "that", "not", "no", "so", "as", "if",
            })
            return _FALLBACK


# Module-level singleton — loaded once at import time
_STOPWORDS: frozenset = _load_stopwords()

# Domain-specific noise words to strip in addition to NLTK stopwords
_DOMAIN_NOISE = frozenset({
    "null", "none", "true", "false", "required", "preferred", "strong",
    "ability", "experience", "years", "year", "plus", "including",
})

_ALL_STOPWORDS = _STOPWORDS | _DOMAIN_NOISE


# ─────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────

def _flatten_value(val: Any) -> str:
    """Recursively flatten any JSON value to a plain string."""
    if val is None:
        return ""
    if isinstance(val, bool):
        return ""
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        return " ".join(_flatten_value(v) for v in val)
    if isinstance(val, dict):
        return " ".join(_flatten_value(v) for v in val.values())
    return str(val)


def _tokenize(text: str) -> set:
    """
    Normalize text → lowercase → strip punctuation → split →
    remove stopwords + domain noise → remove single-char tokens.
    """
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)      # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()
    tokens = set(text.split())
    tokens -= _ALL_STOPWORDS
    tokens = {t for t in tokens if len(t) > 1}
    return tokens


def _extract_tokens(normalized_json: Dict[str, Any]) -> set:
    """Extract all tokens from every value in the normalized JSON dict."""
    parts = []
    for key, val in normalized_json.items():
        flat = _flatten_value(val)
        if flat.strip():
            parts.append(flat)
    combined = " ".join(parts)
    tokens = _tokenize(combined)
    logger.debug("Extracted %d tokens from JSON (%d keys)", len(tokens), len(normalized_json))
    return tokens


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────

def compute_overlap(
    normalized_jd: Dict[str, Any],
    normalized_resume: Dict[str, Any],
) -> float:
    """
    Compute Jaccard keyword overlap between a normalized JD and resume.

    Score = |intersection| / |union| × 100  → float in [0, 100].

    Args:
        normalized_jd:     Normalized job description dict.
        normalized_resume: Normalized resume dict.

    Returns:
        Overlap score rounded to 2 decimal places.
    """
    logger.debug("Computing keyword overlap...")

    jd_tokens = _extract_tokens(normalized_jd)
    resume_tokens = _extract_tokens(normalized_resume)

    logger.debug(
        "JD tokens: %d | Resume tokens: %d", len(jd_tokens), len(resume_tokens)
    )

    if not jd_tokens and not resume_tokens:
        logger.warning("Both JD and resume produced zero tokens — returning 0.")
        return 0.0

    intersection = jd_tokens & resume_tokens
    union = jd_tokens | resume_tokens

    if not union:
        logger.warning("Token union is empty — returning 0.")
        return 0.0

    jaccard = len(intersection) / len(union)
    score = round(jaccard * 100, 2)

    logger.info(
        "Keyword overlap | intersection=%d union=%d jaccard=%.4f score=%.2f",
        len(intersection), len(union), jaccard, score,
    )
    return score
