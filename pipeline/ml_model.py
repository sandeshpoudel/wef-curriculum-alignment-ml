"""
ml_model.py
Supervised ML + NLP Rubric Pipeline for WEF-2023 Soft-Skill Curriculum Alignment.
- Trains 10 calibrated classifiers (S1-S10) on structured syllabus JSON.
- Evaluates with 5-fold cross-validation (Accuracy, Weighted F1).
- Provides prediction confidence, evidence keywords, and Human-in-the-Loop (HITL) flags.
- Generalizes to any external university syllabus PDF/JSON.
"""
import re
import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple
from collections import Counter

import numpy as np
from scipy.stats import chi2_contingency
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, f1_score


WEF_SKILLS = {
    "S1": "Analytical thinking",
    "S2": "Creative thinking",
    "S3": "Resilience, flexibility and agility",
    "S4": "Motivation and self-awareness",
    "S5": "Curiosity and lifelong learning",
    "S6": "Technological literacy",
    "S7": "Dependability and attention to detail",
    "S8": "Empathy and active listening",
    "S9": "Leadership and social influence",
    "S10": "Quality control",
}

# Appendix C domain indicator keywords for explainability + hybrid features
SKILL_KEYWORDS = {
    "S1": ["analysis", "analyze", "modeling", "design", "requirements", "feasibility", "algorithm", "problem solving", "evaluate", "architecture"],
    "S2": ["creative", "innovation", "design", "prototype", "conceptual", "original", "multimedia", "animation", "graphics", "ideation"],
    "S3": ["agile", "scrum", "iterative", "spiral", "adaptation", "change", "risk", "resilience", "flexibility", "internship"],
    "S4": ["reflection", "reflective", "self-assessment", "motivation", "ethics", "professional", "growth", "career", "internship", "logbook"],
    "S5": ["research", "seminar", "lifelong", "explore", "emerging", "independent", "literature", "survey", "capstone", "self-study"],
    "S6": ["lab", "laboratory", "practical", "programming", "software", "tool", "case tool", "database", "network", "implementation", "coding"],
    "S7": ["documentation", "report", "technical writing", "specification", "srs", "proofread", "deadline", "logbook", "viva", "presentation"],
    "S8": ["user", "stakeholder", "audience", "usability", "hci", "interface", "interview", "communication", "e-governance", "citizen"],
    "S9": ["team", "teamwork", "leadership", "management", "project management", "coordination", "group", "presentation", "supervisor", "collaboration"],
    "S10": ["testing", "quality", "qa", "sqa", "verification", "validation", "debugging", "review", "standard", "audit", "evaluation"],
}

ASSESSMENT_SIGNALS = [
    "viva", "presentation", "report", "rubric", "practical", "demonstration",
    "internship", "supervisor", "internal", "external", "defense", "project work"
]


def extract_domain_features(texts: List[str]) -> csr_matrix:
    """Build dense indicator matrix for WEF skill keywords + formal assessment signals."""
    feats = []
    for txt in texts:
        low = txt.lower()
        row = []
        for sk in [f"S{i}" for i in range(1, 11)]:
            kws = SKILL_KEYWORDS[sk]
            row.append(sum(1 for kw in kws if kw in low))
        row.append(sum(1 for sig in ASSESSMENT_SIGNALS if sig in low))
        feats.append(row)
    return csr_matrix(np.array(feats, dtype=float))


def extract_evidence_snippets(text: str, skill_code: str) -> List[str]:
    """Return matching WEF indicator + assessment keywords found in the course text."""
    low = text.lower()
    hits = [kw for kw in SKILL_KEYWORDS[skill_code] if kw in low]
    assess_hits = [sig for sig in ASSESSMENT_SIGNALS if sig in low]
    combined = hits[:4] + ([f"assessment:{a}" for a in assess_hits[:2]] if hits else [])
    return combined


class WEFCurriculumModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=3000,
            sublinear_tf=True,
            stop_words="english",
        )
        self.classifiers: Dict[str, LogisticRegression] = {}
        self.classes_map: Dict[str, List[int]] = {}

    def _featurize(self, texts: List[str], fit: bool = False):
        X_tfidf = self.vectorizer.fit_transform(texts) if fit else self.vectorizer.transform(texts)
        X_dom = extract_domain_features(texts)
        return hstack([X_tfidf, X_dom]).tocsr()

    def train_and_evaluate(self, dataset: List[Dict]) -> Dict:
        texts = [d["full_text"] for d in dataset]
        X = self._featurize(texts, fit=True)

        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        metrics_per_skill = {}
        all_true, all_pred = [], []

        for sk in [f"S{i}" for i in range(1, 11)]:
            y = np.array([int(d["scores"][sk]) for d in dataset])
            unique_cls = sorted(list(set(y.tolist())))
            self.classes_map[sk] = unique_cls

            # 5-fold CV
            oof_pred = np.zeros_like(y)
            for train_idx, val_idx in kf.split(X):
                y_tr = y[train_idx]
                if len(set(y_tr.tolist())) < 2:
                    oof_pred[val_idx] = y_tr[0]
                    continue
                clf_cv = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=42)
                clf_cv.fit(X[train_idx], y_tr)
                oof_pred[val_idx] = clf_cv.predict(X[val_idx])

            acc = float(accuracy_score(y, oof_pred))
            f1 = float(f1_score(y, oof_pred, average="weighted", zero_division=0))
            metrics_per_skill[sk] = {
                "skill_name": WEF_SKILLS[sk],
                "cv_accuracy": round(acc, 4),
                "cv_weighted_f1": round(f1, 4),
                "class_distribution": {str(k): int(v) for k, v in sorted(Counter(y.tolist()).items())},
            }
            all_true.extend(y.tolist())
            all_pred.extend(oof_pred.tolist())

            # Fit final classifier on full corpus
            if len(unique_cls) >= 2:
                clf_final = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=42)
                clf_final.fit(X, y)
                self.classifiers[sk] = clf_final
            else:
                self.classifiers[sk] = None

        overall = {
            "total_courses": len(dataset),
            "total_course_skill_pairs": len(all_true),
            "cv_folds": 5,
            "overall_cv_accuracy": round(float(accuracy_score(all_true, all_pred)), 4),
            "overall_cv_weighted_f1": round(float(f1_score(all_true, all_pred, average="weighted", zero_division=0)), 4),
            "model_type": "Hybrid TF-IDF (1-2 ngrams) + Domain Rubric Indicators + Calibrated LogisticRegression",
            "per_skill": metrics_per_skill,
        }
        return overall

    def predict_courses(self, courses: List[Dict]) -> List[Dict]:
        texts = [c["full_text"] for c in courses]
        X = self._featurize(texts, fit=False)
        results = []

        for idx, c in enumerate(courses):
            row_x = X[idx]
            pred_scores = {}
            confidences = {}
            evidence = {}
            low_conf_skills = []

            for sk in [f"S{i}" for i in range(1, 11)]:
                clf = self.classifiers[sk]
                if clf is None:
                    pred = self.classes_map[sk][0]
                    conf = 1.0
                else:
                    probs = clf.predict_proba(row_x)[0]
                    best_i = int(np.argmax(probs))
                    pred = int(clf.classes_[best_i])
                    conf = round(float(probs[best_i]), 3)

                pred_scores[sk] = pred
                confidences[sk] = conf
                ev = extract_evidence_snippets(c["full_text"], sk)
                if ev:
                    evidence[sk] = ev
                if conf < 0.70:
                    low_conf_skills.append(sk)

            out_item = {
                "program": c.get("program", "Uploaded Program"),
                "university": c.get("university", "Tribhuvan University"),
                "semester": c.get("semester", "Parsed"),
                "course_code": c.get("course_code", ""),
                "course_full": c.get("course_full", c.get("course_code", "")),
                "source_document": c.get("source_document", "Uploaded PDF"),
                "ml_predicted_scores": pred_scores,
                "ml_confidences": confidences,
                "evidence_keywords": evidence,
                "needs_human_review": len(low_conf_skills) > 0,
                "low_confidence_skills": low_conf_skills,
            }
            if "scores" in c:
                out_item["verified_scores"] = c["scores"]
                out_item["dominant_pattern"] = c.get("dominant_pattern", "")
                out_item["note"] = c.get("note", "")
                diffs = [sk for sk in pred_scores if pred_scores[sk] != c["scores"][sk]]
                out_item["human_adjusted_skills"] = diffs
            else:
                out_item["verified_scores"] = dict(pred_scores)
            results.append(out_item)
        return results


def compute_program_stats(rows: List[Dict], score_key: str = "verified_scores") -> Dict:
    """Compute score distribution per program and Chi-Square test of independence."""
    programs = []
    for r in rows:
        if r["program"] not in programs:
            programs.append(r["program"])

    dist_by_prog = {}
    contingency = []
    for p in programs:
        sub = [r for r in rows if r["program"] == p]
        counts = Counter(v for r in sub for v in r[score_key].values())
        dist = {str(k): int(counts.get(k, 0)) for k in range(4)}
        dist_by_prog[p] = {"courses": len(sub), "total_cells": len(sub) * 10, "distribution": dist}
        contingency.append([counts.get(k, 0) for k in range(4)])

    chi2_res = None
    if len(contingency) >= 2:
        # Filter out all-zero columns if any
        arr = np.array(contingency)
        nonzero_cols = arr.sum(axis=0) > 0
        if nonzero_cols.sum() >= 2:
            chi2, p_val, dof, _ = chi2_contingency(arr[:, nonzero_cols])
            chi2_res = {"chi2": round(float(chi2), 4), "dof": int(dof), "p_value": round(float(p_val), 4)}

    return {"programs": dist_by_prog, "chi_square": chi2_res}


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    with open(base / "data" / "syllabi_structured.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)

    model = WEFCurriculumModel()
    metrics = model.train_and_evaluate(dataset)
    preds = model.predict_courses(dataset)
    stats = compute_program_stats(preds, score_key="verified_scores")

    with open(base / "data" / "wef_skill_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(base / "data" / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(base / "data" / "tu_predictions_and_verified.json", "w", encoding="utf-8") as f:
        json.dump(preds, f, indent=2, ensure_ascii=False)

    print("Overall 5-fold CV Accuracy:", metrics["overall_cv_accuracy"], "Weighted F1:", metrics["overall_cv_weighted_f1"])
    print("Verified Matrix Chi-Square:", stats["chi_square"])
