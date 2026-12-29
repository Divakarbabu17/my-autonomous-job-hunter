"""Turn an application form into answers, using only information the user has verified.

Rules (never broken):
* Personal details come from the contact details the user confirmed in the Profile tab.
* The user's application profile (profile_facts.py) is used first for everything it covers.
* Anything else comes from an answer the user typed for this application, or chose to reuse.
* Answers the user gave before are reused (see memory.py): work authorisation, sponsorship and
  salary only for jobs in the same country; declarations only when the user opted in, and only
  for the identical wording.
* Optional questions we cannot answer truthfully are left blank; required ones go to the user.
* Demographic (EEO) questions are left blank, or "decline to answer" when they are required
  and that option exists. The agent never answers them on the user's behalf.
"""

from __future__ import annotations

import hashlib
import mimetypes
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.services.applications.forms import FormField, FormSchema
from app.services.applications.memory import find_saved
from app.services.applications.profile_facts import fit_to_field, lookup

ACCEPTED_RESUME_TYPES = {".pdf", ".docx", ".doc"}
PER_APPLICATION_ROLES = {"legal", "sponsorship", "work_authorization"}  # the user answers these
CONTACT_ROLES = {
    "first_name": "first_name", "last_name": "last_name", "email": "email", "phone": "phone",
    "linkedin": "linkedin", "github": "github", "website": "website", "city": "city",
}
DECLINE_WORDS = ("decline", "prefer not", "not wish", "don't wish", "do not wish", "rather not")


@dataclass
class Answer:
    key: str
    label: str
    role: str
    kind: str
    value: str | None  # None for files (see documents)
    source: str  # profile | saved | user | generated | document | declined
    required: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PendingQuestion:
    key: str
    label: str
    role: str
    kind: str
    options: list[str]
    reason: str  # legal | custom_question | missing_information | eeo
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Document:
    kind: str  # resume | cover_letter
    filename: str
    media_type: str
    content: bytes

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


@dataclass
class ApplicationPlan:
    answers: list[Answer] = field(default_factory=list)
    pending: list[PendingQuestion] = field(default_factory=list)
    documents: dict[str, Document] = field(default_factory=dict)  # field key -> document
    resume: Document | None = None
    cover_letter_text: str | None = None

    @property
    def complete(self) -> bool:
        return not self.pending

    def answers_json(self) -> list[dict[str, Any]]:
        return [a.to_dict() for a in self.answers]


@dataclass
class ApplicantContext:
    contact: dict[str, str]
    contact_verified: bool
    full_name: str | None
    headline: str | None
    years_experience: int | None
    skills: list[str]
    resumes: list[dict[str, Any]]
    saved_answers: list[dict[str, str]]
    willing_to_relocate: bool | None = None
    # Contact fields the user typed in themselves (e.g. answering an application question):
    # usable even before the whole Profile contact form is confirmed.
    confirmed_fields: set[str] = field(default_factory=set)
    # The user's structured application profile (see profile_facts.py); used before saved answers.
    application_profile: dict[str, Any] = field(default_factory=dict)


class MissingResumeError(ValueError):
    pass


def select_resume(resumes: list[dict[str, Any]], job_skills: list[str], family_skills: set[str] | None = None) -> Document:
    """The uploaded resume (PDF/DOCX) whose skills overlap most with the job."""
    wanted = {s.lower() for s in job_skills} | {s.lower() for s in (family_skills or set())}
    best: tuple[int, int, dict[str, Any]] | None = None
    for index, entry in enumerate(resumes):
        path = Path(entry.get("path", ""))
        if path.suffix.lower() not in ACCEPTED_RESUME_TYPES or not path.is_file():
            continue
        overlap = len(wanted & {s.lower() for s in entry.get("skills", [])})
        candidate = (overlap, index, entry)  # later upload wins a tie
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    if best is None:
        uploaded = ", ".join(Path(r.get("path", "")).suffix or "?" for r in resumes) or "none"
        raise MissingResumeError(
            "Employers' forms need your resume as PDF or DOCX; upload one in the Profile tab "
            f"(uploaded so far: {uploaded})."
        )
    entry = best[2]
    path = Path(entry["path"])
    filename = entry.get("filename") or path.name
    media_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    return Document("resume", filename, media_type, path.read_bytes())


def cover_letter(context: ApplicantContext, company: str, title: str, matching_skills: list[str]) -> str:
    """A short letter built only from verified profile facts; no claims beyond the resume."""
    name = context.full_name or " ".join(
        p for p in (context.contact.get("first_name"), context.contact.get("last_name")) if p
    )
    intro = f"I am applying for the {title} role at {company}."
    background = []
    if context.headline:
        background.append(f"I work as a {context.headline.rstrip('.')}")
    if context.years_experience:
        background.append(f"with {context.years_experience}+ years of professional experience")
    sentence = (" ".join(background) + ".") if background else ""
    skills = [s for s in matching_skills if s in context.skills][:6]
    skills_line = (
        f"The role's requirements match my hands-on experience with {', '.join(skills[:-1])} and {skills[-1]}."
        if len(skills) > 1 else (f"The role matches my hands-on experience with {skills[0]}." if skills else "")
    )
    contact = " · ".join(v for v in (context.contact.get("email"), context.contact.get("phone")) if v)
    body = "\n\n".join(p for p in (
        f"Dear {company} hiring team,",
        " ".join(p for p in (intro, sentence) if p),
        skills_line,
        "My resume is attached with the details. Thank you for considering my application.",
        f"Kind regards,\n{name}" + (f"\n{contact}" if contact else ""),
    ) if p)
    return body


def _choose_option(options: list[str], answer: str) -> str | None:
    wanted = answer.strip().lower()
    for option in options:
        if option.strip().lower() == wanted:
            return option
    return None


def _yes_no(options: list[str], value: bool) -> str | None:
    word = "yes" if value else "no"
    return next((o for o in options if o.strip().lower().startswith(word)), None)


def build_plan(
    schema: FormSchema,
    context: ApplicantContext,
    *,
    company: str,
    title: str,
    job_skills: list[str],
    matching_skills: list[str],
    user_answers: dict[str, str] | None = None,
    family_skills: set[str] | None = None,
    job_country: str | None = None,
    job_location: str | None = None,
) -> ApplicationPlan:
    user_answers = user_answers or {}
    plan = ApplicationPlan()

    def answer(f: FormField, value: str | None, source: str) -> None:
        plan.answers.append(Answer(f.key, f.label, f.role, f.kind, value, source, f.required))

    def pending(f: FormField, reason: str, explanation: str) -> None:
        plan.pending.append(PendingQuestion(f.key, f.label, f.role, f.kind, f.options, reason, explanation))

    for f in schema.fields:
        typed = user_answers.get(f.key)
        if typed is not None and str(typed).strip() != "":
            value = str(typed).strip()
            if f.options and f.kind in ("select", "radio") and not _choose_option(f.options, value):
                pending(f, "custom_question", f"'{value}' is not one of the form's options.")
            else:
                answer(f, _choose_option(f.options, value) or value if f.options else value, "user")
            continue

        if f.kind == "file":
            if f.role == "resume" or (f.role == "custom" and f.required and plan.resume is None):
                try:
                    plan.resume = plan.resume or select_resume(context.resumes, job_skills, family_skills)
                except MissingResumeError as exc:
                    if f.required or f.role == "resume":
                        pending(f, "missing_information", str(exc))
                    continue
                plan.documents[f.key] = plan.resume
                answer(f, plan.resume.filename, "document")
            elif f.role == "cover_letter":
                if f.required:
                    plan.cover_letter_text = plan.cover_letter_text or cover_letter(context, company, title, matching_skills)
                    letter = Document("cover_letter", "cover_letter.txt", "text/plain", plan.cover_letter_text.encode("utf-8"))
                    plan.documents[f.key] = letter
                    answer(f, letter.filename, "generated")
            elif f.required:
                pending(f, "custom_question", "The form asks for a file the agent does not have.")
            continue

        if f.role == "cover_letter" and f.kind == "textarea":
            if f.required:
                plan.cover_letter_text = plan.cover_letter_text or cover_letter(context, company, title, matching_skills)
                answer(f, plan.cover_letter_text, "generated")
            continue

        if context.application_profile:
            facts = lookup(f, context.application_profile, company=company, job_country=job_country, job_location=job_location)
            if facts is not None:
                chosen = fit_to_field(f, facts)
                if chosen:
                    for value in chosen:
                        answer(f, value, "profile")
                elif f.required:
                    pending(f, "custom_question", f"Your application profile says '{', '.join(facts)}', which does not fit this question's options.")
                continue

        if f.role == "eeo":
            decline = next((o for o in f.options if any(w in o.lower() for w in DECLINE_WORDS)), None)
            if f.required and decline:
                answer(f, decline, "declined")
            elif f.required:
                pending(f, "eeo", "A required demographic question; only you can answer it.")
            continue

        if f.role in CONTACT_ROLES or f.role in ("full_name", "preferred_name"):
            needed = {"full_name": ("first_name", "last_name"), "preferred_name": ("first_name",)}.get(
                f.role, (CONTACT_ROLES.get(f.role, f.role),)
            )
            if not context.contact_verified and not all(n in context.confirmed_fields for n in needed):
                # Nothing personal is typed anywhere unless the user confirmed or typed it.
                if f.required:
                    pending(f, "missing_information", "Confirm your contact details in the Profile tab.")
                continue
            contact = context.contact
            if f.role == "full_name":
                value = " ".join(p for p in (contact.get("first_name"), contact.get("last_name")) if p) or None
            elif f.role == "preferred_name":
                value = contact.get("preferred_name") or contact.get("first_name")
            else:
                value = contact.get(CONTACT_ROLES[f.role])
            if value:
                answer(f, value, "profile")
            elif f.required:
                pending(f, "missing_information", f"Add your {f.role.replace('_', ' ')} in the Profile tab.")
            continue

        if f.role == "relocation" and context.willing_to_relocate is not None and f.options:
            choice = _yes_no(f.options, bool(context.willing_to_relocate))
            if choice:
                answer(f, choice, "profile")
                continue

        entry = find_saved(context.saved_answers, f.label, f.role, job_country)
        if entry is not None:
            reuse = entry["answer"]
            if f.kind == "checkbox" and len(f.options) <= 1:
                answer(f, reuse, "saved")
                continue
            if f.options and f.kind in ("select", "radio", "checkbox"):
                choice = _choose_option(f.options, reuse)
                if choice:  # a saved answer that isn't one of this form's options is not forced
                    answer(f, choice, "saved")
                    continue
            else:
                answer(f, reuse, "saved")
                continue

        if not f.required:
            continue  # optional and not known: leave blank rather than guess
        if f.role == "legal":
            pending(f, "legal", "A declaration only you can make.")
        elif f.role in PER_APPLICATION_ROLES:
            pending(f, "legal", f"Only you can answer this for {job_country or 'this country'}; your answer is saved for other jobs there.")
        else:
            pending(f, "custom_question", "The employer asks a question your profile does not answer.")
    return plan
