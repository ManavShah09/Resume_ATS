"""
scoring.py

Two public functions:
  - calculate_llm_score(llm_scores)   → weighted LLM-only score (0–100)
  - calculate_composite_score(...)    → final blended score from all three layers
"""

import logging
from typing import Any, Dict, Optional

from scoring_config import LLM_CATEGORY_WEIGHTS, SCORING_WEIGHTS

logger = logging.getLogger(__name__)


def calculate_llm_score(llm_scores: Dict[str, Any]) -> float:
    """
    Calculates the LLM-only weighted score from per-category LLM scores.

    Each category contributes: category_score * weight.
    Returns a float in [0, 100].
    """
    logger.debug("Calculating LLM score from %d categories", len(llm_scores))
    raw = 0.0

    for category, weight in LLM_CATEGORY_WEIGHTS.items():
        cat_data = llm_scores.get(category, {})
        score = cat_data.get("score", 0) if isinstance(cat_data, dict) else 0
        contribution = score * weight
        logger.debug(
            "  [LLM] %-25s score=%-4s weight=%.2f contribution=%.2f",
            category, score, weight, contribution,
        )
        raw += contribution

    logger.info("LLM score: %.2f", raw)
    return round(raw, 2)


# Keep the old name as an alias for backward compatibility
calculate_score = calculate_llm_score


def calculate_composite_score(
    llm_scores: Dict[str, Any],
    semantic_score: float,
    keyword_score: float,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """
    Blends the three scoring layers into a final composite score.

    Args:
        llm_scores:     Raw LLM category scores dict from the comparer agent.
        semantic_score: ChromaDB cosine similarity score in [0, 100].
        keyword_score:  Jaccard keyword overlap score in [0, 100].
        weights:        Optional override dict with keys:
                          'semantic_similarity', 'keyword_overlap', 'llm_evaluation'
                        If None, uses SCORING_WEIGHTS from scoring_config.py.
                        Weights are auto-normalized so they don't need to sum to 1.

    Returns a dict:
        {
            "final_score":      float,  # composite score 0–100
            "llm_score":        float,  # LLM-only weighted score
            "semantic_score":   float,
            "keyword_score":    float,
            "weights_used":     dict,   # normalized weights actually applied
        }
    """
    logger.debug(
        "Calculating composite score | semantic=%.2f keyword=%.2f",
        semantic_score, keyword_score,
    )

    w = weights if weights is not None else SCORING_WEIGHTS
    logger.debug("Raw weights: %s", w)

    # Auto-normalize weights
    total = sum(w.values())
    if total == 0:
        logger.error("All scoring weights are zero — cannot compute composite score.")
        raise ValueError("Scoring weights must not all be zero.")

    norm_w = {k: v / total for k, v in w.items()}
    logger.debug("Normalized weights: %s", {k: round(v, 4) for k, v in norm_w.items()})

    llm_score = calculate_llm_score(llm_scores)

    print("semantic_score", semantic_score)
    print("keyword_score", keyword_score)
    print("llm_score", llm_score)

    sem_contrib  = semantic_score * norm_w.get("semantic_similarity", 0)
    kw_contrib   = keyword_score  * norm_w.get("keyword_overlap", 0)
    llm_contrib  = llm_score      * norm_w.get("llm_evaluation", 0)
    composite    = sem_contrib + kw_contrib + llm_contrib

    logger.info(
        "Composite score | semantic=%.2f×%.4f=%.2f | keyword=%.2f×%.4f=%.2f | "
        "llm=%.2f×%.4f=%.2f | final=%.2f",
        semantic_score,  norm_w.get("semantic_similarity", 0), sem_contrib,
        keyword_score,   norm_w.get("keyword_overlap", 0),     kw_contrib,
        llm_score,       norm_w.get("llm_evaluation", 0),      llm_contrib,
        composite,
    )

    result = {
        "final_score":    round(composite, 2),
        "llm_score":      llm_score,
        "semantic_score": round(semantic_score, 2),
        "keyword_score":  round(keyword_score, 2),
        "weights_used":   {k: round(v, 4) for k, v in norm_w.items()},
    }
    logger.debug("Composite result: %s", result)
    return result
