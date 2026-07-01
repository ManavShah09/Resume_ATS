# 🧠 AI-Powered Resume Scoring System

An intelligent, multi-layer resume scoring engine built with **FastAPI**, **Azure AI**, and **ChromaDB**. It normalizes both Job Descriptions and Resumes into structured JSON using an LLM, then evaluates candidates using a three-layer scoring pipeline — LLM evaluation, semantic similarity, and keyword overlap.

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                        RECRUITER WORKFLOW                   │
│                                                             │
│  Job Description ──► LLM Normalization ──► Stored Job JSON  │
│                                                ▼            │
│  Resume (PDF/DOCX) ──► LLM Normalization ──► Resume JSON   │
│                                                ▼            │
│         ┌──────────────────────────────────────────┐        │
│         │           3-LAYER SCORING ENGINE          │        │
│         │                                          │        │
│         │  🤖 LLM Evaluation   (65% weight)        │        │
│         │  🔍 Semantic Similarity (20% weight)     │        │
│         │  🔤 Keyword Overlap    (15% weight)      │        │
│         └──────────────────────────────────────────┘        │
│                                ▼                            │
│                    Final Candidate Score (0–100)            │
└─────────────────────────────────────────────────────────────┘
```

### Why This Approach?

| Problem (Before) | Solution (After) |
|---|---|
| Full JD processed for every resume | JD normalized once, reused forever |
| High token consumption | Structured JSON comparison reduces tokens |
| Inconsistent scoring | Deterministic Python weighted scoring |
| Black-box results | Per-category breakdowns + strengths/concerns |

---

## 📁 Project Structure

```
workspace/
├── app.py                  # FastAPI app with all API endpoints
├── scoring.py              # LLM + composite score calculation engine
├── scoring_config.py       # Configurable weights for scoring categories
├── keyword_overlap.py      # Keyword/Jaccard overlap scoring layer
├── chroma_store.py         # ChromaDB semantic similarity layer
├── extraction.py           # PDF/DOCX text extraction
├── agent_manager.py        # Azure AI agent lifecycle management
├── database.py             # SQLAlchemy DB setup (async SQLite)
├── models.py               # Pydantic request/response models
├── conftest.py             # Pytest fixtures and configuration
├── test_resume_scoring.py  # End-to-end integration tests
├── requirements.txt        # Python dependencies
├── .env.example            # Template for environment variables
└── problem_statement.md    # Original problem statement & design doc
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- An **Azure AI Foundry** project with an LLM deployment (e.g., `gpt-4o-mini`)
- An **Azure OpenAI** resource with a text-embedding deployment (e.g., `text-embedding-3-small`)

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd <repo-directory>
```

### 2. Set Up a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

```bash
cp .env.example .env
```

Open `.env` and fill in your Azure credentials (see [Configuration](#configuration) below).

### 5. Run the Server

```bash
uvicorn app:app --reload
```

The API will be available at `http://127.0.0.1:8000`.  
Interactive docs: `http://127.0.0.1:8000/docs`

---

## ⚙️ Configuration

Copy `.env.example` to `.env` and populate all values:

| Variable | Description |
|---|---|
| `PROJECT_CONNECTION_STRING` | Azure AI Foundry project connection string (from project Overview page) |
| `MODEL_DEPLOYMENT_NAME` | Name of your deployed LLM (e.g., `gpt-4o-mini`) |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI resource endpoint URL |
| `AZURE_OPENAI_API_KEY` | Azure OpenAI API key |
| `EMBEDDING_DEPLOYMENT_NAME` | Embedding model deployment name (e.g., `text-embedding-3-small`) |
| `AZURE_OPENAI_API_VERSION` | API version string (e.g., `2024-02-15-preview`) |

### Scoring Weights

Adjust category weights in [`scoring_config.py`](scoring_config.py):

```python
# LLM per-category weights (must sum to 1.0)
LLM_CATEGORY_WEIGHTS = {
    "required_skills":     0.25,
    "job_responsibilities": 0.20,
    "experience":          0.15,
    "leadership":          0.15,
    "domain":              0.10,
    "tools":               0.05,
    "education":           0.05,
    "certifications":      0.05,
}

# Blend weights for the three scoring layers
SCORING_WEIGHTS = {
    "llm_evaluation":      0.65,
    "semantic_similarity": 0.20,
    "keyword_overlap":     0.15,
}
```

---

## 📡 API Endpoints

### `POST /jd/normalize`
Normalize a raw Job Description text into a structured JSON schema and store it in the database.

**Request Body:**
```json
{
  "job_role": "Senior Data Engineer",
  "jd_text": "We are looking for a Senior Data Engineer...",
  "custom_schema": null
}
```

**Response:** Normalized JD JSON stored and returned.

---

### `POST /resume/normalize`
Normalize a raw resume text into a structured JSON schema matching the stored JD schema.

**Request Body:**
```json
{
  "job_role": "Senior Data Engineer",
  "resume_text": "John Doe\nSenior Data Engineer with 7 years of experience..."
}
```

---

### `POST /resume/score`
Score a pre-normalized resume JSON against a stored Job Description.

**Request Body:**
```json
{
  "job_role": "Senior Data Engineer",
  "normalized_resume": { ... }
}
```

**Response:**
```json
{
  "job_role": "Senior Data Engineer",
  "final_score": 78.45,
  "llm_score": 81.20,
  "semantic_score": 72.10,
  "keyword_score": 65.30,
  "weights_used": { "llm_evaluation": 0.65, "semantic_similarity": 0.20, "keyword_overlap": 0.15 },
  "category_scores": { ... },
  "strengths": ["..."],
  "concerns": ["..."]
}
```

---

### `POST /resume/upload_and_score`
Upload a PDF or DOCX resume file and run the full pipeline (extract → normalize → score) in one shot.

**Form Data:**
- `job_role` (string) — must match a previously normalized JD
- `file` (file upload) — PDF or DOCX resume

---

## 📊 Scoring Breakdown

The final score is a **weighted composite** of three layers:

| Layer | Method | Default Weight |
|---|---|---|
| 🤖 LLM Evaluation | Per-category scoring via Azure AI Foundry | 65% |
| 🔍 Semantic Similarity | Cosine similarity via ChromaDB + Azure OpenAI embeddings | 20% |
| 🔤 Keyword Overlap | Jaccard-based keyword overlap on normalized fields | 15% |

### Score Bands

| Score | Rating |
|---|---|
| 81–100 | ✅ Strong match — recommend for interview |
| 61–80 | 🟡 Good match — worth reviewing |
| 40–60 | 🟠 Moderate match — consider with reservations |
| 21–39 | 🔴 Weak match — significant gaps |
| 0–20 | ❌ Poor match — does not meet baseline requirements |

---

## 🧪 Running Tests

The test suite runs end-to-end scoring against a real API instance and generates an Excel report.

```bash
# Start the server first
uvicorn app:app --reload

# In a separate terminal, run the tests
pytest test_resume_scoring.py -v
```

Test results (including per-resume score breakdowns) are saved to the `test_results/` directory as `.xlsx` files.

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| API Framework | [FastAPI](https://fastapi.tiangolo.com/) |
| LLM / Agent | [Azure AI Foundry](https://azure.microsoft.com/en-us/products/ai-foundry) |
| Embeddings | [Azure OpenAI](https://azure.microsoft.com/en-us/products/ai-services/openai-service) |
| Vector Store | [ChromaDB](https://www.trychroma.com/) |
| Database | SQLite (async via [SQLAlchemy](https://www.sqlalchemy.org/) + [aiosqlite](https://github.com/omnilib/aiosqlite)) |
| Text Extraction | Custom PDF/DOCX parser (`extraction.py`) |
| Testing | [pytest](https://pytest.org/) + [openpyxl](https://openpyxl.readthedocs.io/) |

---

## 🔒 Security Notes

- **Never commit your `.env` file.** It is listed in `.gitignore`.
- Rotate your `AZURE_OPENAI_API_KEY` immediately if it is ever accidentally exposed.
- Use [Azure Managed Identity](https://learn.microsoft.com/en-us/azure/active-directory/managed-identities-azure-resources/overview) in production instead of API keys.

---

## 📄 License

This project is for internal/educational use. Please review your Azure service agreements before deploying in a production environment.
