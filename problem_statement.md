# AI-Based Resume Scoring System using Normalized Job & Resume JSON

## Problem Statement

### Current Architecture

In the existing recruitment workflow, every incoming resume is directly compared against the complete Job Description (JD) using an LLM. This approach has several limitations:

* High token consumption
* Repeated processing of the same Job Description
* Slower scoring process
* Inconsistent comparisons due to unstructured text

---

# Proposed Architecture

Instead of processing the Job Description every time a candidate applies, normalize the Job Description once and reuse it for all future resume evaluations.

## High-Level Workflow

### Step 1: Job Creation

```
    Recruiter Creates Job Posting
            │
            ▼
    Large Language Model
            │
            ▼
    Normalize Job Description
            │
            ▼
    Store Standardized Job JSON
```

---

### Step 2: Resume Processing

```
    Recruiting Case Created
            │
            ▼
    Large Language Model
            │
            ▼
    Normalize Resume
            │
            ▼
    Compare Resume JSON
          with
    Stored Job JSON
            │
            ▼
    Generate Section-wise Scores
            │
            ▼
    Python Weighted Scoring Engine
            │
            ▼
    Final Candidate Score
```

---

# Solution Components

## 1. Job Normalization

Whenever a recruiter creates a new job posting:

* Extract structured information from the Job Description
* Normalize it into a standard JSON schema
* Store the normalized JSON for future comparisons

This process happens only once per job.

---

## 2. Resume Normalization

Whenever a candidate applies:

* Parse the resume
* Extract structured information
* Convert it into the same normalized schema

---

## 3. Resume vs Job Comparison

The LLM compares the normalized Resume JSON against the normalized Job JSON and generates:

* Skill Match
* Responsibility Match
* Experience Match
* Leadership Match
* Domain Match
* Tool Match
* Education Match
* Certification Match
* Candidate Strengths
* Candidate Concerns

---

## 4. Weighted Scoring

Instead of allowing the LLM to calculate the overall score, use Python to compute the final weighted score.

Benefits:

* Deterministic calculations
* Easy weight customization
* Better explainability
* Consistent scoring across all candidates

---

# Example

## Sample Job

Job Description: - Join our dynamic team as an Accounting Team Lead, where you'll play a pivotal role in overseeing and guiding our accounting department to ensure financial accuracy and efficiency. In this leadership position, you will manage a team     of skilled accountants, providing mentorship and fostering a collaborative environment. Your key responsibilities will include overseeing financial reporting, budgeting, and compliance, as well as implementing process improvements to enhance productivity.     We are seeking a candidate with a strong background in accounting, excellent analytical skills, and proven leadership experience. 

Education: - A bachelor's degree in accounting or finance is required, and a CPA certification is preferred. If you are a detail-oriented professional with a passion for numbers and a knack for leading teams to success, we invite you to apply and be a part of     our growing organization. 

Duties and Responsibilities: - Oversee daily accounting operations and ensure accuracy of financial data. - Lead and mentor the accounting team to achieve departmental goals. - Prepare and review financial statements and reports. - Ensure compliance with     accounting standards and regulations. - Coordinate and manage the month-end and year-end closing processes. - Develop and implement accounting policies and procedures. - Collaborate with other departments to support overall business objectives. -     Analyze financial data to identify trends and provide insights. - Assist in budgeting and forecasting activities. - Manage and resolve accounting discrepancies and irregularities. - Support external audits and provide necessary documentation. - Monitor     and improve internal controls and processes. - Ensure timely and accurate processing of accounts payable and receivable. - Maintain and update the general ledger and chart of accounts. - Handle special projects and ad-hoc financial analysis as required.     Education and Training: - Bachelor's degree in Accounting, Finance, or a related field is required. - Certified Public Accountant (CPA) designation is preferred. 

Knowledge Skills and Experience: - Extensive experience in financial accounting and reporting. - Proficiency in accounting software and advanced Excel skills. - Strong leadership and team management abilities. - Excellent communication and interpersonal     skills. - Detail-oriented with strong analytical and problem-solving capabilities. - Proven track record of process improvement and efficiency enhancement.

---

# Normalized Job JSON

```json
{
  "job_title": "Accounting Team Lead",
  "role_type": "Accounting / Finance",
  "seniority": "Team Lead / Manager",

  "required_skills": [
    "financial accounting",
    "financial reporting",
    "budgeting",
    "forecasting",
    "compliance",
    "accounts payable",
    "accounts receivable",
    "general ledger",
    "internal controls",
    "audit support",
    "financial analysis",
    "accounting standards"
  ],

  "job_responsibilities": [
    "oversee daily accounting operations",
    "prepare financial statements",
    "review financial reports",
    "coordinate month-end close",
    "coordinate year-end close",
    "manage accounting discrepancies",
    "develop accounting policies",
    "support external audits",
    "maintain general ledger",
    "handle ad-hoc financial analysis"
  ],

  "leadership": [
    "lead accounting team",
    "mentor accountants",
    "manage team performance",
    "foster collaboration",
    "drive departmental goals"
  ],

  "responsibility_level": [
    "overseeing accounting operations",
    "reviewing work rather than only preparing",
    "owning close processes",
    "implementing process improvements",
    "cross-functional collaboration"
  ],

  "domain_experience": [
    "accounting",
    "finance"
  ],

  "tools": [
    "accounting software",
    "advanced Excel"
  ],

  "education": [
    "Bachelor's degree in Accounting",
    "Bachelor's degree in Finance",
    "related field"
  ],

  "certifications": {
    "preferred": [
      "CPA"
    ]
  },

  "soft_skills": [
    "communication",
    "interpersonal skills",
    "attention to detail",
    "analytical thinking",
    "problem solving"
  ],

  "process_improvement": [
    "implement accounting policies",
    "improve internal controls",
    "enhance productivity",
    "efficiency improvement"
  ]
}
```

---

# Resume Normalization Schema

```json
{
  "candidate_name": "",
  "current_title": "",
  "years_experience": 0,
  "education": [],
  "certifications": [],
  "skills": [],
  "tools": [],
  "responsibilities": [],
  "leadership": [],
  "industries": [],
  "achievements": [],
  "soft_skills": [],
  "languages": [],
  "projects": []
}
```

---

# LLM Matching Output

After comparing the Resume JSON against the Job JSON, the LLM produces structured scoring.

```json
{
  "required_skills": {
    "score": 95
  },

  "job_responsibilities": {
    "score": 90
  },

  "experience": {
    "score": 100,
    "years": 12
  },

  "leadership": {
    "score": 95
  },

  "domain": {
    "score": 100
  },

  "tools": {
    "score": 90
  },

  "education": {
    "score": 100
  },

  "certifications": {
    "score": 100
  },

  "achievements": {
    "score": 95
  },

  "strengths": [
    "Strong enterprise architecture experience",
    "Extensive cloud leadership",
    "Relevant certifications"
  ],

  "concerns": [
    "Limited Azure experience"
  ]
}
```

---

# Weighted Scoring Configuration

| Category             | Weight |
| -------------------- | ------ |
| Required Skills      | 25%    |
| Job Responsibilities | 20%    |
| Experience           | 15%    |
| Leadership           | 15%    |
| Domain Experience    | 10%    |
| Tools                | 5%     |
| Education            | 5%     |
| Certifications       | 5%     |

---

# Final Score Calculation

Python calculates the overall score using the weighted average.

Example:

```
Final Score =
(95 × 0.25)
+
(90 × 0.20)
+
(100 × 0.15)
+
(95 × 0.15)
+
(100 × 0.10)
+
(90 × 0.05)
+
(100 × 0.05)
+
(100 × 0.05)

= 94.25
```

Rounded Result:

```
Final Candidate Score = 94.2 / 100
```

---

# Advantages of the Proposed Architecture

* Normalize each Job Description only once.
* Reduce repeated LLM processing.
* Lower token consumption and inference cost.
* Improve scoring consistency.
* Enable deterministic weighted scoring through Python.
* Easily adjust scoring weights without modifying prompts.
* Store structured Job and Resume data for analytics and future enhancements.
* Faster evaluation of multiple candidates against the same job.
* More explainable and auditable recruitment decisions.