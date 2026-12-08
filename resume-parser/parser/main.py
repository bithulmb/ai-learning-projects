import argparse
import csv
import traceback
from pathlib import Path
from extract import extract_text
from llm import parse_resume
from schema import Resume


CSV_FIELDS = [
    "file",
    "name",
    "email",
    "phone",
    "location",
    "total_years_experience",
    "skills",
    "experience",
    "education",
]


def _resume_to_row(filename: str, resume: Resume) -> dict[str, object]:
    experience_summary = "; ".join(
        f"{job.role} @ {job.company} ({job.start_date or '?'} - {job.end_date or '?'})"
        for job in resume.experience
    )
    education_summary = "; ".join(
        f"{deg.degree}{f' ({deg.field_of_study})' if deg.field_of_study else ''} - {deg.institution}"
        f"{f' ({deg.graduation_year})' if deg.graduation_year else ''}"
        for deg in resume.education
    )
    return {
        "file": filename,
        "name": resume.name,
        "email": resume.email or "",
        "phone": resume.phone or "",
        "location": resume.location or "",
        "total_years_experience": resume.total_years_experience,
        "skills": "; ".join(resume.skills),
        "experience": experience_summary,
        "education": education_summary,
    }


def process_resumes(input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(input_dir.rglob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {input_dir}")
        return

    rows: list[dict[str, object]] = []
    failed: list[tuple[str, str]] = []

    for pdf_path in pdf_files:
        print(f"Processing {pdf_path.name}...")
        try:
            text = extract_text(str(pdf_path))
            resume = parse_resume(text)
            out_path = output_dir / f"{pdf_path.stem}.json"
            out_path.write_text(resume.model_dump_json(indent=2), encoding="utf-8")
            rows.append(_resume_to_row(pdf_path.name, resume))
        except Exception as exc:
            print(f"  Failed: {exc}")
            traceback.print_exc()
            failed.append((pdf_path.name, str(exc)))

    if rows:
        csv_path = output_dir / "resumes.csv"
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved combined CSV to {csv_path}")

    print(f"Done: {len(rows)} succeeded, {len(failed)} failed.")
    if failed:
        print("Failed files:")
        for name, err in failed:
            print(f"  - {name}: {err}")


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Batch parse PDF resumes into JSON and CSV.")
    parser.add_argument(
        "input_dir",
        nargs="?",
        type=Path,
        default=base_dir / "resumes" / "resume-test-data" / "resumes",
        help="Directory containing PDF resumes",
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        type=Path,
        default=base_dir / "output",
        help="Directory to write parsed JSON files and resumes.csv",
    )
    args = parser.parse_args()
    process_resumes(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
