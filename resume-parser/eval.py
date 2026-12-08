"""
Stage 6: Evaluate the resume parser against the answer key.

Usage:
    python evaluate.py --pred output --key resumes/resume-test-data/answer_key

Compares each output/<name>.json with answer_key/<name>.json and reports
per-field accuracy, hallucinations and misses.
"""

import argparse
import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path


# ---------------------------------------------------------------- helpers
def norm(s) -> str:
    """Lowercase, drop punctuation and extra spaces: 'B.Tech.' -> 'btech'."""
    if s is None:
        return ""
    s = str(s).lower().replace("&", "and")
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def digits(s) -> str:
    return re.sub(r"\D", "", s or "")


def similar(a, b) -> float:
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


class Score:
    """Collects pass/fail results per field across all resumes."""

    def __init__(self):
        self.results = defaultdict(list)   # field -> [True/False, ...]
        self.failures = []                 # (file, field, message)

    def check(self, file, field, ok, message=""):
        self.results[field].append(bool(ok))
        if not ok:
            self.failures.append((file, field, message))


# ------------------------------------------------------- field comparisons
def compare_optional(score, file, field, expected, predicted, same):
    """Compare a field that may be null. Labels the two different kinds of error."""
    if expected is None and predicted is None:
        score.check(file, field, True)
    elif expected is None:
        score.check(file, field, False, f"HALLUCINATED: expected null, got {predicted!r}")
    elif predicted is None:
        score.check(file, field, False, f"MISSED: expected {expected!r}, got null")
    else:
        score.check(file, field, same(expected, predicted), f"WRONG: expected {expected!r}, got {predicted!r}")


def same_text(a, b):
    return norm(a) == norm(b)


def same_phone(a, b):
    return digits(a)[-10:] == digits(b)[-10:]


def same_location(a, b):
    # 'Pune, India' vs 'Pune' -> compare just the city
    return norm(a.split(",")[0]) == norm(b.split(",")[0])


def date_ok(expected, predicted):
    """
    Exact match, OR:
      - expected is year-only ('2019') and predicted is in that year ('2019-01')
      - same year and within 2 months (for vague dates like 'Summer 2018')
    """
    if expected == predicted:
        return True
    if not expected or not predicted or "Present" in (expected, predicted):
        return False
    ey, py = expected[:4], predicted[:4]
    if ey != py:
        return False
    if len(expected) == 4:
        return True
    if len(predicted) == 4:
        return False  # model lost information it had
    return abs(int(expected[5:7]) - int(predicted[5:7])) <= 2


def set_scores(expected, predicted):
    """Precision / recall / F1 for lists where order doesn't matter (skills)."""
    e = {norm(x) for x in expected}
    p = {norm(x) for x in predicted}
    tp = len(e & p)
    precision = tp / len(p) if p else (1.0 if not e else 0.0)
    recall = tp / len(e) if e else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1, e - p, p - e


def match_items(expected, predicted, key, threshold=0.75):
    """
    Pair up expected and predicted items (jobs, degrees) by similarity of key(item).
    Greedy: best pairs first. Returns (pairs, unmatched_expected, unmatched_predicted).
    """
    candidates = []
    for i, e in enumerate(expected):
        for j, p in enumerate(predicted):
            s = similar(key(e), key(p))
            if s >= threshold:
                candidates.append((s, i, j))
    candidates.sort(reverse=True)
    used_e, used_p, pairs = set(), set(), []
    for s, i, j in candidates:
        if i not in used_e and j not in used_p:
            pairs.append((expected[i], predicted[j]))
            used_e.add(i)
            used_p.add(j)
    missed = [e for i, e in enumerate(expected) if i not in used_e]
    extra = [p for j, p in enumerate(predicted) if j not in used_p]
    return pairs, missed, extra


# ------------------------------------------------------------ main logic
def evaluate_resume(score, file, key, pred):
    exp = key["expected"]

    # Simple fields
    score.check(file, "name", same_text(exp["name"], pred.get("name")),
                f"expected {exp['name']!r}, got {pred.get('name')!r}")
    compare_optional(score, file, "email", exp["email"], pred.get("email"), same_text)
    compare_optional(score, file, "phone", exp["phone"], pred.get("phone"), same_phone)
    compare_optional(score, file, "location", exp["location"], pred.get("location"), same_location)

    # Skills: precision (no junk) and recall (nothing missed)
    p, r, f1, missed, extra = set_scores(exp["skills"], pred.get("skills", []))
    score.results["skills_precision"].append(p)
    score.results["skills_recall"].append(r)
    if missed:
        score.failures.append((file, "skills", f"MISSED: {sorted(missed)}"))
    if extra:
        score.failures.append((file, "skills", f"EXTRA (check: junk or valid?): {sorted(extra)}"))

    # Jobs: did we find the right jobs, and are their details right?
    job_key = lambda j: f"{j['company']} {j['role']}"
    pairs, missed_jobs, extra_jobs = match_items(exp["experience"], pred.get("experience", []), job_key)
    for j in missed_jobs:
        score.check(file, "jobs_found", False, f"MISSED job: {job_key(j)}")
    for j in extra_jobs:
        score.check(file, "jobs_no_extra", False, f"EXTRA job (hallucinated?): {job_key(j)}")
    for e, p in pairs:
        score.check(file, "jobs_found", True)
        score.check(file, "jobs_no_extra", True)
        score.check(file, "job_start_date", date_ok(e["start_date"], p.get("start_date")),
                    f"{job_key(e)}: start expected {e['start_date']!r}, got {p.get('start_date')!r}")
        score.check(file, "job_end_date", date_ok(e["end_date"], p.get("end_date")),
                    f"{job_key(e)}: end expected {e['end_date']!r}, got {p.get('end_date')!r}")
    if not exp["experience"] and not pred.get("experience"):
        score.check(file, "jobs_no_extra", True)   # fresher correctly has no jobs

    # Education
    edu_key = lambda d: d["institution"]
    pairs, missed_edu, extra_edu = match_items(exp["education"], pred.get("education", []), edu_key, 0.6)
    for d in missed_edu:
        score.check(file, "education_found", False, f"MISSED degree: {d['degree']} @ {d['institution']}")
    for d in extra_edu:
        score.check(file, "education_no_extra", False, f"EXTRA degree: {d['degree']} @ {d['institution']}")
    for e, p in pairs:
        score.check(file, "education_found", True)
        score.check(file, "education_no_extra", True)
        score.check(file, "graduation_year", e["graduation_year"] == p.get("graduation_year"),
                    f"{e['institution']}: year expected {e['graduation_year']}, got {p.get('graduation_year')}")

    # Years of experience (your Python code, not the model)
    want = key["expected_years_experience"]["overlaps_counted_once"]
    got = pred.get("total_years_experience")
    if got is not None:
        score.check(file, "years_experience", abs(got - want) <= 0.1,
                    f"expected {want}, got {got}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="folder with your parser's JSON outputs")
    ap.add_argument("--key", required=True, help="answer_key folder")
    ap.add_argument("--report", default="eval_report.json")
    args = ap.parse_args()

    score = Score()
    for key_path in sorted(Path(args.key).glob("*.json")):
        key = json.loads(key_path.read_text(encoding="utf-8"))
        file = key_path.stem
        pred_path = Path(args.pred) / key_path.name

        if "expected_behavior" in key:          # e.g. scanned PDF: should fail cleanly
            score.check(file, "handles_bad_input", not pred_path.exists(),
                        "expected a clean failure (no output), but an output file exists")
            continue
        if not pred_path.exists():
            score.check(file, "file_parsed", False, "no output file (parser failed?)")
            continue
        score.check(file, "file_parsed", True)
        evaluate_resume(score, file, key, json.loads(pred_path.read_text(encoding="utf-8")))

    # ---- report
    print("\nFIELD ACCURACY")
    print("-" * 44)
    summary = {}
    for field, vals in score.results.items():
        acc = sum(vals) / len(vals)
        summary[field] = round(acc, 3)
        bar = "#" * round(acc * 20)
        print(f"{field:<20} {acc:6.1%}  {bar:<20} (n={len(vals)})")
    overall = sum(summary.values()) / len(summary)
    print("-" * 44)
    print(f"{'OVERALL':<20} {overall:6.1%}")

    if score.failures:
        print(f"\nFAILURES ({len(score.failures)})")
        for file, field, msg in score.failures:
            print(f"  [{file}] {field}: {msg}")
    else:
        print("\nNo failures.")

    Path(args.report).write_text(json.dumps(
        {"overall": round(overall, 3), "fields": summary,
         "failures": [{"file": f, "field": fl, "message": m} for f, fl, m in score.failures]},
        indent=2), encoding="utf-8")
    print(f"\nSaved report to {args.report}")


if __name__ == "__main__":
    main()