# WEF-2023 IT Curriculum Alignment - ML & Human-in-the-Loop Prototype

**Author:** Sandesh Poudel  
**Program:** Masters in E-Governance, Faculty of Science, Health and Technology, Nepal Open University (NOU)  
**Thesis:** *Evaluating the Alignment of Nepalese Undergraduate IT Curricula with Global IT Industry Soft Skills Standards*

---

## Overview

This repository contains the reproducible **PDF → Structured JSON → Supervised ML/NLP → Human-in-the-Loop Verification** pipeline and interactive web dashboard developed for evaluating undergraduate IT curricula (**BCA**, **BIT**, and **B.Sc. CSIT** at Tribhuvan University) against the **World Economic Forum (WEF) Core Skills 2023** framework.

It also includes a **generalizable upload mode** so any university or academic institution can upload a syllabus PDF and automatically generate a 0–3 WEF Curriculum Alignment Matrix.

### Scoring Rubric (0–3 Constructive Alignment Scale)
| Score | Label | Meaning |
| :---: | :--- | :--- |
| **0** | Absent | No documentary evidence of the skill in objectives, topics, practicals, or assessment. |
| **1** | Implicit | Suggested by course structure or activities, but not explicitly stated. |
| **2** | Explicit | Clearly stated in objectives, outcomes, or topic outlines, without explicit formal assessment. |
| **3** | Explicit + Assessed | Explicitly stated **and** tied to formal assessment (practicals, reports, viva, presentations, or rubrics). |

---

## Key Results
* **Dataset:** 109 core courses across BCA (37), BIT (36), and B.Sc. CSIT (36) = **1,090 course-skill pairs** (`S1–S10`).
* **ML Model:** Hybrid TF-IDF (1–2 n-grams) + WEF Domain Rubric Indicator features with calibrated `LogisticRegression` classifiers.
* **5-Fold Cross-Validation:** **83.94% Overall Accuracy**, **83.84% Weighted F1**.
* **Chi-Square ($\chi^2$) Test of Independence:** $\chi^2 = 4.5378$, $df = 6$, **$p = 0.6043$** ($p > 0.05$), confirming that the formal soft-skill assessment gap is systemic across all three TU programs.

---

## Project Structure

```text
curriculum_ai_prototype/
├── app.py                              # FastAPI web server & REST APIs
├── start_prototype.bat                 # Windows one-click launcher
├── requirements.txt                    # Python dependencies
├── .gitignore
├── pipeline/
│   ├── pdf_parser.py                   # PDF/DOCX -> Structured JSON parser (TU + external PDFs)
│   ├── ml_model.py                     # Feature extraction, ML training/CV, prediction & Chi-Square
│   └── update_thesis_doc.py            # Script used to update thesis methodology text
├── data/
│   ├── ground_truth_matrix.json        # 109-course verified scores (Appendices G, H, I)
│   ├── syllabi_structured.json         # Extracted structured JSON corpus (PDF/DOCX text + scores)
│   ├── wef_skill_model.pkl             # Trained multi-output ML model
│   ├── model_metrics.json              # 5-fold CV accuracy & F1 per WEF skill
│   └── tu_predictions_and_verified.json# ML predictions, confidences, evidence & verified scores
└── static/
    └── index.html                      # Interactive 4-tab browser dashboard (Tailwind + Chart.js)
```

---

## Quick Start (Run Locally)

### 1. Clone & Install Dependencies
```bash
git clone <your-github-repo-url>
cd curriculum_ai_prototype
pip install -r requirements.txt
```

### 2. Run the Web Dashboard
```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Then open **`http://127.0.0.1:8000`** in your browser.  
*(On Windows, you can also double-click `start_prototype.bat`.)*

### 3. Re-train / Re-evaluate the ML Model (Optional)
```bash
python pipeline/ml_model.py
```

---

## Features in the Browser UI
1. **Pipeline & ML Metrics:** Interactive charts of score distributions (Table 9), Chi-Square results, and 5-fold CV accuracy/F1 per WEF skill.
2. **TU Matrix (BCA / BIT / CSIT):** Filterable 109-course matrix with a toggle between **Human-Verified Final** and **Raw ML Predictions**, confidence scores, extracted evidence keywords, and CSV export.
3. **Parsed JSON Corpus:** Inspect the structured JSON extracted from the official syllabus PDFs.
4. **Other University Syllabus:** Upload any external university syllabus PDF (or paste text) to parse courses into JSON, predict `S1–S10` alignment scores, perform inline human-in-the-loop verification, and export the generated matrix as CSV.
