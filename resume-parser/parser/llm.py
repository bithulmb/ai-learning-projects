import os
import re
import time
import groq
from dotenv import load_dotenv
from groq import Groq
from pydantic import ValidationError
from schema import Resume

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"])
MODEL = "openai/gpt-oss-20b"

SYSTEM_PROMPT = """You extract structured data from resumes.
Rules:
- Only use information explicitly in the resume. Never guess or invent.
- If a field is not present, use null (or an empty list).
- For ongoing jobs (e.g. "till date", "now", "current"), use "Present" as end_date.
- If a season is given (e.g. "Summer 2018 (3 months)"), map it to typical months (e.g. 2018-05 to 2018-07). Use YYYY only when no month or season is stated.
- Extract all technical skills, tools, and libraries mentioned anywhere (including in summaries or parentheses, e.g. "Python (mostly pandas)" -> "Python", "pandas").
- Keep skill names short and standard (e.g. "Python", "React", "AWS")."""


def _normalize(s: str) -> str:
    return " ".join(s.lower().split())


def check_grounding(resume: Resume, text: str) -> list[str]:
    """Verify key extracted facts actually appear in the source resume text."""
    problems: list[str] = []
    norm_text = _normalize(text)
    digits_text = re.sub(r"\D", "", text)

    if resume.name and _normalize(resume.name) not in norm_text:
        problems.append(f"name {resume.name!r} not found in resume text")

    if resume.email and resume.email.strip().lower() not in text.lower():
        problems.append(f"email {resume.email!r} not found in resume text")

    if resume.phone:
        phone_digits = re.sub(r"\D", "", resume.phone)
        if phone_digits and phone_digits not in digits_text:
            problems.append(f"phone {resume.phone!r} not found in resume text")

    for job in resume.experience:
        if job.company and _normalize(job.company) not in norm_text:
            problems.append(f"company {job.company!r} not found in resume text")

    for deg in resume.education:
        if deg.institution and _normalize(deg.institution) not in norm_text:
            problems.append(f"institution {deg.institution!r} not found in resume text")

    return problems


def parse_resume(text: str, max_retries: int = 2, system_prompt: str = SYSTEM_PROMPT) -> Resume:
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Resume:\n\n{text}"},
    ]

    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                temperature=0,  # extraction should be consistent, not creative
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "resume",
                        "schema": Resume.model_json_schema(),
                    },
                },
            )
        except groq.RateLimitError:
            if attempt == max_retries:
                raise
            wait = 2 ** attempt * 5  # 5s, 10s, 20s
            print(f"  Rate limited, waiting {wait}s...")
            time.sleep(wait)
            continue
        except groq.BadRequestError as e:  # output broke the schema
            if attempt == max_retries:
                raise
            messages.append({
                "role": "user",
                "content": f"Your output was rejected: {e}. Return valid JSON matching the schema.",
            })
            continue

        raw = response.choices[0].message.content
        try:
            if raw is None:
                raise ValueError("Model returned an empty response (content is None).")
            resume = Resume.model_validate_json(raw)
            problems = check_grounding(resume, text)
            if problems:
                raise ValueError("Facts not found in the resume:\n- " + "\n- ".join(problems))
            return resume
        except (ValidationError, ValueError) as exc:
            if attempt == max_retries:
                raise
            if raw is not None:
                messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": f"Your previous output failed validation:\n{exc}\n\nPlease fix the JSON to match the schema and only use facts present in the resume.",
            })

    raise RuntimeError("Unreachable")
