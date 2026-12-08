# Resume Parser

Batch PDF resume parser that extracts structured candidate data using the Groq API (`response_format` with JSON Schema), validates and grounds the output with Pydantic, computes total years of experience in Python, and exports both per-resume JSON files and a combined CSV.

## What It Does

- **PDF text extraction** (`parser/extract.py`): Extracts text from all pages using `pymupdf` and rejects scanned/image-only PDFs (< 50 characters) with a clear `ValueError`.
- **Structured LLM extraction & retries** (`parser/llm.py`):
  - Calls Groq (`openai/gpt-oss-20b`) with `response_format={"type": "json_schema", ...}` and `temperature=0`.
  - Runs `check_grounding()` to verify that extracted `name`, `email`, `phone`, `company`, and `institution` values actually appear in the resume text.
  - Retries up to 2 times on `ValidationError`, grounding failures (`ValueError`), `groq.BadRequestError`, and `groq.RateLimitError` (with exponential backoff).
- **Validated schema & experience math** (`parser/schema.py`):
  - Validates dates (`YYYY`, `YYYY-MM`, `Present`) and ensures `start_date <= end_date` using month indices.
  - Computes `total_years_experience` in Python via a Pydantic `@computed_field`, merging overlapping or adjacent job intervals so concurrent roles are only counted once.
- **Batch export** (`parser/main.py`): Processes a folder of PDFs, writes `<name>.json` for each resume, combines all results into `resumes.csv` (`utf-8-sig` for Excel compatibility), and logs full tracebacks for any failed files.

## How to Run

From the repository root (with `GROQ_API_KEY` set in `.env`):

```bash
# Run with default folders (resume-parser/resumes/resume-test-data/resumes -> resume-parser/output)
uv run resume-parser/parser/main.py

# Or pass custom input and output directories
uv run resume-parser/parser/main.py path/to/resumes path/to/output
```

## Evaluation

Run [eval.py](eval.py) against the test dataset answer keys:

```bash
cd resume-parser
uv run eval.py --pred output --key resumes/resume-test-data/answer_key
```

Current score: **100.0% overall** (`n=7` parsed resumes, `1` scanned PDF properly rejected, `0` failures).

## Sample Output

Per-resume JSON (`output/01_clean_senior_dev.json`):

```json
{
  "name": "Priya Raman",
  "email": "priya.raman@example.com",
  "phone": "+91 98450 12345",
  "location": "Bengaluru, India",
  "skills": [
    "Python",
    "Go",
    "PostgreSQL",
    "Redis",
    "Kafka",
    "Docker",
    "Kubernetes",
    "AWS",
    "Django"
  ],
  "experience": [
    {
      "company": "Kestrel Payments",
      "role": "Senior Backend Engineer",
      "start_date": "2023-01",
      "end_date": "Present",
      "highlights": [
        "Led redesign of the payouts service handling 2M+ transactions/day",
        "Cut p99 API latency from 480ms to 120ms with Redis caching and query tuning",
        "Mentored 4 junior engineers"
      ]
    },
    {
      "company": "Nimbus Logistics",
      "role": "Backend Engineer",
      "start_date": "2019-07",
      "end_date": "2022-12",
      "highlights": [
        "Built shipment-tracking APIs in Go used by 300+ enterprise clients",
        "Migrated monolith to event-driven services on Kafka"
      ]
    },
    {
      "company": "Brightline Software",
      "role": "Associate Software Engineer",
      "start_date": "2018-06",
      "end_date": "2019-06",
      "highlights": [
        "Developed internal billing tools in Python and Django"
      ]
    }
  ],
  "education": [
    {
      "institution": "RV College of Engineering",
      "degree": "B.E.",
      "field_of_study": "Computer Science",
      "graduation_year": 2018
    }
  ],
  "total_years_experience": 8.6
}
```

A combined `resumes.csv` is also generated in the output folder with columns: `file`, `name`, `email`, `phone`, `location`, `total_years_experience`, `skills`, `experience`, and `education`.

## Lessons Learned

1. **Compute deterministic math in Python, not the LLM**: `total_years_experience` is a `@computed_field` excluded from `Resume.model_json_schema()`, so the model never guesses it. Merging overlapping intervals in Python avoids double-counting concurrent roles, and using a configurable `AS_OF` date keeps tests reproducible over time.
2. **Schema validation does not prevent hallucinations**: Structured outputs guarantee valid JSON types, not factual accuracy. Adding `check_grounding()` and raising `ValueError` routes invented emails, companies, or institutions straight into the retry loop.
3. **Wrap the API call itself in the retry loop**: Putting `client.chat.completions.create()` inside `try/except` lets you recover from `groq.BadRequestError` (400 schema rejections) and `groq.RateLimitError` (429 TPM limits common in batch runs).
4. **Never compare mixed-format date strings**: Because the schema allows both `YYYY` and `YYYY-MM`, string comparison (`"2020-03" > "2020"`) evaluates to `True` and falsely rejects valid jobs. Converting dates to integer month indices fixes this cleanly.
5. **Small batch-processing details matter**: Opening CSVs with `encoding="utf-8-sig"` prevents Excel from garbling `₹` and non-ASCII characters; printing tracebacks on exceptions prevents silent bugs; and `argparse` makes the script reusable across folders.
6. **Use evals to target prompt fixes**: Running `eval.py` revealed that all 4 initial misses came from `04_messy_dates.pdf` (parenthetical `"pandas"` and `"Summer 2018 (3 months)"`). Adding two explicit prompt rules in `parser/llm.py` raised the overall score from 98.3% to 100.0%.
