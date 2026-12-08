from datetime import date
from pydantic import BaseModel, Field, computed_field, model_validator

YEAR_MONTH = r"^\d{4}(-(0[1-9]|1[0-2]))?$"           # 2021 or 2021-06
YEAR_MONTH_OR_PRESENT = r"^(\d{4}(-(0[1-9]|1[0-2]))?|Present)$"
AS_OF = date.today()

class Job(BaseModel):
    company: str
    role: str
    start_date: str | None = Field(None, pattern=YEAR_MONTH,
        description="YYYY-MM, or YYYY if month unknown. Never invent a month.")
    end_date: str | None = Field(None, pattern=YEAR_MONTH_OR_PRESENT,
        description="YYYY-MM, YYYY, or 'Present' for a current job.")
    highlights: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def start_before_end(self):
        if self.start_date and self.end_date and self.end_date != "Present":
            start = _to_month_index(self.start_date, is_end=False, present_idx=0)
            end = _to_month_index(self.end_date, is_end=True, present_idx=0)
            if start > end:
                raise ValueError(f"{self.company}: start_date {self.start_date} is after end_date {self.end_date}")
        return self

class Degree(BaseModel):
    institution: str
    degree: str
    field_of_study: str | None = None
    graduation_year: int | None = None

class Resume(BaseModel):
    name: str
    email: str | None = None
    phone: str | None = None
    location: str | None = None
    skills: list[str] = Field(default_factory=list)
    experience: list[Job] = Field(default_factory=list)
    education: list[Degree] = Field(default_factory=list)

    @computed_field
    @property
    def total_years_experience(self) -> float:
        """Compute total years of experience in Python, counting overlapping months once."""
        return years_experience(self, as_of=AS_OF)


def years_experience(resume: Resume, as_of: date | None = None) -> float:
    """Compute total years of experience as of `as_of`, counting overlapping months once."""
    ref_date = as_of or AS_OF
    present_idx = ref_date.year * 12 + (ref_date.month - 1)
    intervals: list[tuple[int, int]] = []

    for job in resume.experience:
        if not job.start_date:
            continue
        start_idx = _to_month_index(job.start_date, is_end=False, present_idx=present_idx)
        if job.end_date:
            end_idx = _to_month_index(job.end_date, is_end=True, present_idx=present_idx)
        else:
            # Count a job with a start date but no end date as 1 month rather than guessing Present.
            end_idx = start_idx
        if end_idx >= start_idx:
            intervals.append((start_idx, end_idx))

    if not intervals:
        return 0.0

    intervals.sort()
    merged: list[list[int]] = [[intervals[0][0], intervals[0][1]]]
    for start, end in intervals[1:]:
        if start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    total_months = sum(end - start + 1 for start, end in merged)
    return round(total_months / 12, 1)


def _to_month_index(value: str, *, is_end: bool, present_idx: int) -> int:
    if value == "Present":
        return present_idx
    if len(value) == 4:
        year = int(value)
        month = 12 if is_end else 1
    else:
        year_str, month_str = value.split("-")
        year, month = int(year_str), int(month_str)
    return year * 12 + (month - 1)