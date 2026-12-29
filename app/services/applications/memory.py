"""Answers the user gave once, reused on later application forms.

Matching, in order:
1. The same question wording (normalised), e.g. "How did you hear about this job?".
2. For common questions, the same *meaning* even if worded differently: "Most Recent Employer"
   on one site fills "Current company" on another (see ROLE_REUSABLE).

Answers whose truth depends on the job's country (work authorisation, visa sponsorship, salary)
are saved per country and only reused for jobs in that same country.

Declarations (legal role) are reused only when the user explicitly chose to, and only for the
exact same wording, so an employer-specific consent is always asked again.
"""

from __future__ import annotations

from typing import Any

from app.services.applications.forms import normalise_question

COUNTRY_SCOPED_ROLES = {"work_authorization", "sponsorship", "salary"}
ROLE_REUSABLE = {
    "current_company", "current_title", "notice_period", "how_heard", "salary",
    "work_authorization", "sponsorship", "relocation",
}
# Shown in the Profile tab so the user can answer the most common questions up front.
COMMON_QUESTIONS = {
    "current_company": "Current / most recent employer",
    "current_title": "Current / most recent job title",
    "notice_period": "Notice period / earliest start date",
    "how_heard": "How did you hear about this job?",
}


def make_entry(question: str, answer: str, role: str | None = None, country: str | None = None, legal: bool = False) -> dict[str, Any]:
    scoped = role in COUNTRY_SCOPED_ROLES
    return {
        "question": question.strip(),
        "key": normalise_question(question),
        "answer": str(answer).strip(),
        "role": role,
        "country": (country or None) if scoped else None,
        "legal": bool(legal or role == "legal"),
    }


def entry_id(entry: dict[str, Any]) -> str:
    return f"{entry.get('key')}@{entry.get('country') or ''}"


def upsert(saved: list[dict[str, Any]], entry: dict[str, Any]) -> list[dict[str, Any]]:
    by_id = {entry_id(e): e for e in saved}
    if entry.get("role") in ROLE_REUSABLE and entry.get("role") != "relocation":
        # One answer per meaning (and country): a new "current company" replaces the old one.
        by_id = {
            k: e for k, e in by_id.items()
            if not (e.get("role") == entry["role"] and (e.get("country") or None) == entry.get("country"))
        }
    by_id[entry_id(entry)] = entry
    return list(by_id.values())


def find_saved(saved: list[dict[str, Any]], label: str, role: str, country: str | None) -> dict[str, Any] | None:
    key = normalise_question(label)
    scoped = role in COUNTRY_SCOPED_ROLES

    def country_ok(entry: dict[str, Any]) -> bool:
        if scoped:
            return bool(country) and (entry.get("country") or "").lower() == country.lower()
        return True

    exact = next((e for e in saved if e.get("key") == key and country_ok(e)), None)
    if exact is not None:
        return exact
    if role == "legal":
        return None  # declarations: exact wording only
    if role in ROLE_REUSABLE:
        return next((e for e in saved if e.get("role") == role and country_ok(e)), None)
    return None
