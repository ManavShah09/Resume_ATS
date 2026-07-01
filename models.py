from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List

class JDUploadRequest(BaseModel):
    job_role: str = Field(..., description="The role or title of the job.")
    jd_text: str = Field(..., description="The full job description text.")
    custom_schema: Optional[Dict[str, Any]] = Field(None, description="Optional custom JSON schema for this role. If not provided, a default will be used.")

class JDResponse(BaseModel):
    job_role: str
    normalized_jd: Dict[str, Any]

class ResumeNormalizeRequest(BaseModel):
    job_role: str = Field(..., description="The job role to fetch the schema for.")
    resume_text: str = Field(..., description="The full resume text.")

class ResumeNormalizeResponse(BaseModel):
    job_role: str
    normalized_resume: Dict[str, Any]

class ResumeScoreRequest(BaseModel):
    job_role: str = Field(..., description="The job role to compare against.")
    normalized_resume: Dict[str, Any] = Field(..., description="The normalized resume JSON.")

class ResumeScoreResponse(BaseModel):
    job_role: str
    final_score: float
    category_scores: Dict[str, Any]
    strengths: List[str]
    concerns: List[str]
    normalized_resume: Optional[Dict[str, Any]] = None
    normalized_jd: Optional[Dict[str, Any]] = None
    # Scoring layer breakdown
    llm_score: Optional[float] = None
    semantic_score: Optional[float] = None
    keyword_score: Optional[float] = None
    weights_used: Optional[Dict[str, float]] = None
