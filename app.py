"""
app.py
FastAPI Web Application for the WEF-2023 Curriculum Alignment ML Prototype.
Run: uvicorn app:app --host 127.0.0.1 --port 8000
"""
import csv
import io
import json
import pickle
from pathlib import Path
from typing import List, Dict

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pipeline.pdf_parser import parse_arbitrary_university_pdf
from pipeline.ml_model import WEF_SKILLS, compute_program_stats, WEFCurriculumModel

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="WEF-2023 Curriculum Alignment ML Prototype", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

with open(DATA_DIR / "wef_skill_model.pkl", "rb") as f:
    MODEL: WEFCurriculumModel = pickle.load(f)

with open(DATA_DIR / "model_metrics.json", "r", encoding="utf-8") as f:
    MODEL_METRICS: Dict = json.load(f)

with open(DATA_DIR / "tu_predictions_and_verified.json", "r", encoding="utf-8") as f:
    TU_MATRIX: List[Dict] = json.load(f)

with open(DATA_DIR / "syllabi_structured.json", "r", encoding="utf-8") as f:
    TU_JSON_CORPUS: List[Dict] = json.load(f)


class TextSyllabusRequest(BaseModel):
    university: str = "External University"
    program: str = "B.Sc. Computer Science"
    syllabus_text: str


@app.get("/", response_class=HTMLResponse)
def serve_home():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/overview")
def get_overview():
    stats = compute_program_stats(TU_MATRIX, score_key="verified_scores")
    return {
        "skills": WEF_SKILLS,
        "model_metrics": MODEL_METRICS,
        "tu_stats": stats,
    }


@app.get("/api/tu-matrix")
def get_tu_matrix(program: str = "ALL", search: str = ""):
    rows = TU_MATRIX
    if program != "ALL":
        rows = [r for r in rows if r["program"] == program]
    if search.strip():
        q = search.strip().lower()
        rows = [r for r in rows if q in r["course_full"].lower() or q in r["semester"].lower()]
    return {"count": len(rows), "rows": rows}


@app.get("/api/tu-json")
def get_tu_json(program: str = "ALL", limit: int = 200):
    rows = TU_JSON_CORPUS
    if program != "ALL":
        rows = [r for r in rows if r["program"] == program]
    return {"count": len(rows), "courses": rows[:limit]}


@app.post("/api/upload-pdf")
async def upload_syllabus_pdf(
    file: UploadFile = File(...),
    university: str = Form("External University"),
    program: str = Form("Undergraduate IT"),
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf syllabus file.")
    pdf_bytes = await file.read()
    parsed_courses = parse_arbitrary_university_pdf(pdf_bytes, university_name=university, program_name=program)
    if not parsed_courses:
        raise HTTPException(status_code=422, detail="Could not extract selectable text from this PDF. Please upload a text-based PDF or paste syllabus text.")
    predictions = MODEL.predict_courses(parsed_courses)
    stats = compute_program_stats(predictions, score_key="verified_scores")
    return {
        "university": university,
        "program": program,
        "filename": file.filename,
        "parsed_courses_count": len(parsed_courses),
        "parsed_json_sample": parsed_courses[:3],
        "matrix": predictions,
        "stats": stats,
    }


@app.post("/api/predict-text")
def predict_from_text(req: TextSyllabusRequest):
    lines = [ln.strip() for ln in req.syllabus_text.strip().splitlines() if ln.strip()]
    if not lines:
        raise HTTPException(status_code=400, detail="Syllabus text cannot be empty.")
    # Split courses by blank lines or '---' if multiple, else treat as courses
    blocks = [b.strip() for b in req.syllabus_text.split("---") if b.strip()]
    parsed_courses = []
    for i, blk in enumerate(blocks):
        first_line = blk.splitlines()[0].strip()
        code = first_line.split()[0] if first_line else f"EXT-{i+1}"
        parsed_courses.append({
            "university": req.university,
            "program": req.program,
            "course_code": code[:20],
            "course_full": first_line[:90],
            "source_document": "Manual / External Input",
            "full_text": " ".join(blk.splitlines())[:4500],
        })
    predictions = MODEL.predict_courses(parsed_courses)
    stats = compute_program_stats(predictions, score_key="verified_scores")
    return {
        "university": req.university,
        "program": req.program,
        "parsed_courses_count": len(parsed_courses),
        "matrix": predictions,
        "stats": stats,
    }


@app.get("/api/export-tu-csv")
def export_tu_csv():
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Program", "Semester", "Course", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "Dominant Pattern", "Note"])
    for r in TU_MATRIX:
        s = r["verified_scores"]
        writer.writerow([
            r["program"], r["semester"], r["course_full"],
            s["S1"], s["S2"], s["S3"], s["S4"], s["S5"],
            s["S6"], s["S7"], s["S8"], s["S9"], s["S10"],
            r.get("dominant_pattern", ""), r.get("note", "")
        ])
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=TU_Curriculum_Alignment_Matrix.csv"},
    )
