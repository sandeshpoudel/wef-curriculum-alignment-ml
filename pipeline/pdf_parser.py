"""
pdf_parser.py
Extracts structured course JSON from university syllabus PDFs (and DOCX fallback).
Supports both TU syllabi and arbitrary uploaded university syllabus PDFs.
"""
import re
import json
from pathlib import Path
from typing import List, Dict, Optional
import pymupdf
import docx


# Common course code patterns across universities (e.g., CSC116, BIT103, CACS105, CS-301, COMP 202, IT401)
COURSE_CODE_RE = re.compile(
    r"\b([A-Z]{2,6}[\s\-]?\d{3,4}[A-Z]?)\b"
)


def extract_text_from_pdf(pdf_path: str) -> List[Dict]:
    """Extract text page-by-page from a PDF using PyMuPDF."""
    doc = pymupdf.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        txt = page.get_text("text") or ""
        pages.append({"page": i + 1, "text": txt})
    return pages


def parse_tu_pdf_by_courses(pdf_path: str, program_name: str) -> Dict[str, Dict]:
    """
    Parse a TU syllabus PDF (BIT or BSc CSIT) into a dict keyed by normalized course code.
    Looks for course headers like 'Course Code: BIT103' or 'CSC116' / 'Course No.: CSC116'.
    """
    pages = extract_text_from_pdf(pdf_path)
    full_text = "\n".join(p["text"] for p in pages)

    # Split into course blocks using Course Code / Course No. / Course Title markers
    # or standalone course code lines
    lines = [ln.strip() for ln in full_text.splitlines()]
    courses: Dict[str, Dict] = {}
    current_code = None
    current_lines: List[str] = []

    code_line_re = re.compile(
        r"^(?:Course\s*(?:Code|No\.?)\s*[:\-]?\s*)?((?:BIT|CSC|CACS|CAEN|CAMT|CAST|CAIN|CAPJ|MTH|STA|ENG|PHY|MGT|ECO)\s*\d{3})\b",
        re.IGNORECASE,
    )

    for ln in lines:
        m = code_line_re.match(ln)
        if m and len(ln) < 90:
            new_code = re.sub(r"\s+", "", m.group(1).upper())
            if current_code and current_lines:
                _save_course_block(courses, current_code, current_lines, program_name)
            current_code = new_code
            current_lines = [ln]
        elif current_code:
            current_lines.append(ln)

    if current_code and current_lines:
        _save_course_block(courses, current_code, current_lines, program_name)

    return courses


def _save_course_block(courses: Dict[str, Dict], code: str, lines: List[str], program: str):
    text = "\n".join(ln for ln in lines if ln)
    # Keep the longest/richest block if the code appears in TOC first and body later
    if code not in courses or len(text) > len(courses[code]["raw_text"]):
        courses[code] = {
            "course_code": code,
            "program": program,
            "raw_text": text[:6000],
            "objectives": _extract_section(text, ["Course Objectives", "Objectives", "Objective"]),
            "topics": _extract_section(text, ["Course Contents", "Course Description", "Syllabus", "Unit"]),
            "assessment": _extract_section(text, ["Evaluation", "Assessment", "Examination", "Practical", "Laboratory"]),
        }


def _extract_section(text: str, headers: List[str], max_chars: int = 1800) -> str:
    pattern = r"(?i)(?:^|\n)\s*(?:" + "|".join(re.escape(h) for h in headers) + r")\s*[:\-]?\s*\n?(.*?)(?=\n\s*(?:Text\s*Books|Reference\s*Books|References|Evaluation|Course\s*Contents|Laboratory|Practical|$))"
    m = re.search(pattern, text, re.DOTALL)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()[:max_chars]
    return ""


def parse_docx_handbook(docx_path: str) -> Dict[str, Dict]:
    """Parse BIT_BCA_BSc_CSIT_Syllabus_TU.docx tables for structured course summaries (especially BCA)."""
    d = docx.Document(docx_path)
    extracted: Dict[str, Dict] = {}
    for tbl in d.tables:
        for row in tbl.rows:
            cells = [re.sub(r"\s+", " ", c.text).strip() for c in row.cells]
            if len(cells) >= 2:
                joined = " ".join(cells)
                m = COURSE_CODE_RE.search(cells[0] + " " + cells[1])
                if m:
                    code = re.sub(r"[\s\-]+", "", m.group(1).upper())
                    if len(joined) > len(extracted.get(code, {}).get("raw_text", "")):
                        extracted[code] = {
                            "course_code": code,
                            "raw_text": joined,
                            "objectives": "",
                            "topics": " ".join(cells[1:]),
                            "assessment": "",
                        }
    return extracted


def build_tu_structured_dataset(
    ground_truth_path: str,
    bit_pdf: str,
    csit_pdf: str,
    handbook_docx: str,
    out_json_path: str,
) -> List[Dict]:
    """
    Combine parsed TU PDFs + DOCX handbook with the 109 ground-truth courses
    into a unified structured JSON dataset for ML training & verification.
    """
    with open(ground_truth_path, "r", encoding="utf-8") as f:
        gt_courses = json.load(f)

    bit_parsed = parse_tu_pdf_by_courses(bit_pdf, "BIT")
    csit_parsed = parse_tu_pdf_by_courses(csit_pdf, "B.Sc. CSIT")
    docx_parsed = parse_docx_handbook(handbook_docx)

    structured = []
    for item in gt_courses:
        course_str = item["course"]
        m = COURSE_CODE_RE.search(course_str)
        code = re.sub(r"[\s\-]+", "", m.group(1).upper()) if m else ""
        title = course_str.replace(m.group(0), "").strip(" -:") if m else course_str

        prog = item["program"]
        parsed = None
        source = "Curriculum Metadata + Handbook"
        if prog == "BIT" and code in bit_parsed and len(bit_parsed[code]["raw_text"]) > 150:
            parsed = bit_parsed[code]
            source = "BIT Completed Syllabus 1-8.pdf"
        elif prog == "B.Sc. CSIT" and code in csit_parsed and len(csit_parsed[code]["raw_text"]) > 150:
            parsed = csit_parsed[code]
            source = "BScIT Complete syllabus.pdf"
        elif code in docx_parsed:
            parsed = docx_parsed[code]
            source = "BIT_BCA_BSc_CSIT_Syllabus_TU.docx"

        raw_text = parsed["raw_text"] if parsed else f"{item['semester']} {course_str} {item.get('note', '')}"
        # Enrich with title & semester for clean NLP feature representation
        combined_text = f"{course_str}. {item['semester']}. {raw_text}"

        structured.append({
            "program": prog,
            "semester": item["semester"],
            "course_code": code,
            "course_title": title,
            "course_full": course_str,
            "source_document": source,
            "objectives": parsed.get("objectives", "") if parsed else "",
            "topics": parsed.get("topics", "") if parsed else "",
            "assessment": parsed.get("assessment", "") if parsed else "",
            "full_text": re.sub(r"\s+", " ", combined_text).strip()[:4500],
            "scores": item["scores"],
            "dominant_pattern": item.get("dominant_pattern", ""),
            "note": item.get("note", ""),
        })

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(structured, f, indent=2, ensure_ascii=False)
    return structured


def parse_arbitrary_university_pdf(pdf_bytes: bytes, university_name: str = "External University", program_name: str = "Uploaded Program") -> List[Dict]:
    """
    Generalizable PDF -> Structured JSON parser for ANY university syllabus PDF.
    Detects course blocks by course-code patterns; falls back to section/page chunking
    if a syllabus uses non-standard formatting.
    """
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    full_text = "\n".join((p.get_text("text") or "") for p in doc)
    lines = [ln.strip() for ln in full_text.splitlines() if ln.strip()]

    courses: List[Dict] = []
    # Match lines starting with Course Code / Subject Code / or typical code like CS101, IT-204, COMP 301
    header_re = re.compile(
        r"^(?:(?:Course|Subject)\s*(?:Code|No\.?|ID)\s*[:\-]?\s*)?([A-Z]{2,6}[\s\-]?\d{3,4}[A-Z]?)\b(.*)$",
        re.IGNORECASE,
    )

    current_header = None
    current_code = ""
    current_buf: List[str] = []

    for ln in lines:
        m = header_re.match(ln)
        if m and len(ln) < 100 and not re.match(r"^(?:ISBN|ISSN|PAGE|FIG|TABLE|UNIT)\b", m.group(1), re.IGNORECASE):
            if current_header and len(" ".join(current_buf)) > 80:
                courses.append({
                    "university": university_name,
                    "program": program_name,
                    "course_code": current_code,
                    "course_full": current_header,
                    "full_text": re.sub(r"\s+", " ", " ".join(current_buf)).strip()[:4500],
                })
            current_code = re.sub(r"[\s\-]+", "", m.group(1).upper())
            rest = m.group(2).strip(" :-\t")
            current_header = f"{current_code} {rest}".strip() if rest else current_code
            current_buf = [ln]
        elif current_header:
            current_buf.append(ln)

    if current_header and len(" ".join(current_buf)) > 80:
        courses.append({
            "university": university_name,
            "program": program_name,
            "course_code": current_code,
            "course_full": current_header,
            "full_text": re.sub(r"\s+", " ", " ".join(current_buf)).strip()[:4500],
        })

    # Fallback: if no standard course codes were detected, chunk by 40-line segments or pages
    if not courses and full_text.strip():
        for i, page in enumerate(doc):
            txt = re.sub(r"\s+", " ", (page.get_text("text") or "")).strip()
            if len(txt) > 80:
                courses.append({
                    "university": university_name,
                    "program": program_name,
                    "course_code": f"PAGE-{i+1}",
                    "course_full": f"Section / Page {i+1}",
                    "full_text": txt[:4500],
                })

    return courses


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    root = base.parent.parent
    data = build_tu_structured_dataset(
        ground_truth_path=str(base / "data" / "ground_truth_matrix.json"),
        bit_pdf=str(root / "syllabus collection" / "BIT Completed Syllabus 1-8.pdf"),
        csit_pdf=str(root / "syllabus collection" / "BScIT Complete syllabus.pdf"),
        handbook_docx=str(root / "syllabus collection" / "BIT_BCA_BSc_CSIT_Syllabus_TU.docx"),
        out_json_path=str(base / "data" / "syllabi_structured.json"),
    )
    from collections import Counter
    print("Built syllabi_structured.json:", len(data), "courses")
    print("Sources:", dict(Counter(d["source_document"] for d in data)))
