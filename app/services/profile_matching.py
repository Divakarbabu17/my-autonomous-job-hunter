"""Deterministic, explainable job scoring against the candidate's profile families.

The LLM never produces or changes this score. Weights (total 100):

    title fit        30   job title vs. target titles of the family
    skill coverage   35   job's required skills that the candidate's resume contains
    seniority        15   job level vs. candidate seniority (from years of experience)
    experience       10   job's stated minimum years vs. candidate years
    location         10   job country / remote region vs. selected countries

Visa sponsorship then adjusts the score when the candidate needs sponsorship for the
job's country: confirmed 0, possible -3, unknown -6, unavailable caps the score at 40 and
forces "Skip". Missing sponsorship information is never treated as confirmed.

With a target role context (context_matching.py) the final score is
55% this keyword/fact score + 45% the context fit (responsibilities, system scope,
real seniority, domain); without one, the score is exactly the keyword/fact score.
"""

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from app.services.context_matching import TargetContext, context_fit
from app.services.job_matching import level
from app.services.normalization import expand_countries, location_in_region
from app.services.profile import FAMILIES, CandidatePreferences

KEYWORD_SHARE, CONTEXT_SHARE = 0.55, 0.45
WEIGHTS = {"title": 30, "skills": 35, "seniority": 15, "experience": 10, "location": 10}
SPONSORSHIP_ADJUSTMENT = {"confirmed": 0, "possible": -3, "unknown": -6}
ENGINEERING_TITLE = re.compile(
    r"\b(engineer(?:ing)?|developer|sre|architect|programmer|devops|swe)\b", re.I
)
_EXCLUDED_TITLE = re.compile(
    r"\b(sales|account (?:executive|manager)|recruit\w*|marketing|designer|intern(?:ship)?|"
    r"working student|solutions? consultant|customer success|support engineer|field engineer|"
    r"technical writer|legal|counsel|finance|accountant|business development)\b",
    re.I,
)
_TITLE_STOP = {
    "senior", "sr", "staff", "principal", "lead", "junior", "jr", "ii", "iii", "iv", "i",
    "the", "a", "an", "of", "and", "for", "to", "at", "in", "with", "remote", "hybrid",
}


@dataclass
class JobFacts:
    title: str
    country: str | None
    location: str | None
    work_mode: str | None
    required_skills: list[str]
    experience_years_min: int | None
    sponsorship_status: str
    description: str = ""


@dataclass
class MatchResult:
    match_score: int
    recommendation: str
    profile_family: str
    matching_skills: list[str]
    missing_skills: list[str]
    seniority_fit: str
    experience_fit: str
    location_fit: str
    sponsorship_status: str
    sponsorship_note: str
    concerns: list[str]
    breakdown: dict[str, float] = field(default_factory=dict)
    explanation: str = ""
    context: dict[str, Any] | None = None  # context fit details, when a target context is set

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def title_tokens(title: str) -> set[str]:
    words = re.findall(r"[a-z0-9+#]+", title.lower().replace("back-end", "backend").replace("machine learning", "ml"))
    return {word for word in words if word not in _TITLE_STOP}


def title_similarity(job_title: str, target_title: str) -> float:
    job, target = title_tokens(job_title), title_tokens(target_title)
    if not job or not target:
        return 0.0
    return len(job & target) / len(target)


def best_title(job_title: str, targets: list[str]) -> tuple[float, str | None]:
    best, best_target = 0.0, None
    for target in targets:
        score = title_similarity(job_title, target)
        if score > best:
            best, best_target = score, target
    return best, best_target


def is_engineering_role(title: str) -> bool:
    return bool(ENGINEERING_TITLE.search(title)) and not _EXCLUDED_TITLE.search(title)


def in_country_scope(job: JobFacts, prefs: CandidatePreferences) -> bool:
    allowed = expand_countries(prefs.countries)
    if job.country and job.country in allowed:
        return True
    return job.work_mode == "remote" and location_in_region(job.location, prefs.countries)


def candidate_level(years: int | None) -> int:
    if years is None:
        return 3
    if years >= 10:
        return 4
    if years >= 5:
        return 3
    if years >= 2:
        return 2
    return 1


def _seniority(job_title: str, years: int | None) -> tuple[float, str]:
    job_level = level(job_title)
    labels = {1: "junior/entry", 2: "mid-level", 3: "senior", 4: "staff/principal/lead", 5: "director/head"}
    cand = candidate_level(years)
    if job_level in (3, 4):
        return 1.0, f"Good fit: {labels[job_level]} role for a candidate with {years or '?'} years"
    if job_level == 2:
        return 0.6, "Mid-level title: likely below your seniority (titles without a level are often mid/senior)"
    if job_level == 5:
        return (0.5 if cand >= 4 else 0.2), "Director/head-level role: a management step up"
    return 0.0, "Junior/entry-level role: well below your seniority"


def _experience(required: int | None, years: int | None) -> tuple[float, str]:
    if required is None:
        return 0.7, "No minimum experience stated"
    if years is None:
        return 0.5, f"Requires {required}+ years; your years of experience are unknown"
    if years >= required:
        return 1.0, f"Requires {required}+ years; you have {years}"
    return max(0.0, years / required), f"Requires {required}+ years; you have {years}"


def _location(job: JobFacts, prefs: CandidatePreferences) -> tuple[float, str]:
    allowed = expand_countries(prefs.countries)
    where = job.country or job.location or "unknown location"
    if job.country and job.country in allowed:
        if job.country != prefs.current_country and not prefs.willing_to_relocate and job.work_mode != "remote":
            return 0.0, f"{where} requires relocation, which you have not selected"
        return 1.0, f"{where} is in your selected countries" + (f" ({job.work_mode})" if job.work_mode else "")
    if job.work_mode == "remote" and location_in_region(job.location, prefs.countries):
        return 1.0, f"Remote role in your selected region ({job.location})"
    return 0.0, f"{where} is outside your selected countries"


def _sponsorship(job: JobFacts, prefs: CandidatePreferences) -> tuple[int | None, str]:
    """Score adjustment (None = blocking) and a note."""
    status = job.sponsorship_status or "unknown"
    needs = prefs.needs_sponsorship and (job.country is None or job.country != prefs.current_country)
    if not needs:
        return 0, "Sponsorship not required for this location"
    if status == "unavailable":
        return None, "Posting states visa sponsorship is NOT available"
    if status == "confirmed":
        return 0, "Posting states visa sponsorship is available"
    if status == "possible":
        return SPONSORSHIP_ADJUSTMENT["possible"], "Posting suggests sponsorship may be possible; confirm with employer"
    return SPONSORSHIP_ADJUSTMENT["unknown"], "Posting does not mention sponsorship; confirm before applying"


def score_job(
    job: JobFacts,
    prefs: CandidatePreferences,
    candidate_skills: list[str],
    min_score: int = 70,
    context: TargetContext | None = None,
    resume_text: str = "",
) -> MatchResult:
    owned = set(candidate_skills)
    required = list(dict.fromkeys(job.required_skills))
    matching = [skill for skill in required if skill in owned]
    missing = [skill for skill in required if skill not in owned]
    families = prefs.families or list(FAMILIES)

    best: MatchResult | None = None
    for family in families:
        spec = FAMILIES[family]
        targets = list(dict.fromkeys([*prefs.target_titles, *spec["titles"]]))
        title_fit, _ = best_title(job.title, targets)
        core = set(spec["core_skills"])
        # Skill coverage over the job's requirements; core family skills count 1.5x.
        weight = lambda skill: 1.5 if skill in core else 1.0  # noqa: E731
        denominator = sum(weight(skill) for skill in required) or 1.0
        # Postings that name few skills shouldn't score 100% coverage off one keyword.
        denominator = max(denominator, 3.0)
        coverage = sum(weight(skill) for skill in matching) / denominator
        seniority, seniority_note = _seniority(job.title, prefs.years_experience)
        experience, experience_note = _experience(job.experience_years_min, prefs.years_experience)
        location, location_note = _location(job, prefs)
        breakdown = {
            "title": round(WEIGHTS["title"] * min(title_fit, 1.0), 1),
            "skills": round(WEIGHTS["skills"] * min(coverage, 1.0), 1),
            "seniority": round(WEIGHTS["seniority"] * seniority, 1),
            "experience": round(WEIGHTS["experience"] * experience, 1),
            "location": round(WEIGHTS["location"] * location, 1),
        }
        adjustment, sponsorship_note = _sponsorship(job, prefs)
        raw = sum(breakdown.values())
        concerns: list[str] = []
        if adjustment is None:
            score = min(raw, 40)
            breakdown["sponsorship"] = round(score - raw, 1)
            concerns.append(sponsorship_note)
        else:
            score = raw + adjustment
            breakdown["sponsorship"] = float(adjustment)
            if adjustment < 0:
                concerns.append(sponsorship_note)
        if location == 0:
            concerns.append(location_note)
        if seniority < 1:
            concerns.append(seniority_note)
        if experience < 1 and job.experience_years_min is not None:
            concerns.append(experience_note)
        score = int(round(max(0, min(100, score))))
        if adjustment is None or location == 0:
            recommendation = "Skip"
        elif score >= min_score:
            recommendation = "Apply"
        elif score >= max(40, min_score - 20):
            recommendation = "Review"
        else:
            recommendation = "Skip"
        result = MatchResult(
            match_score=score,
            recommendation=recommendation,
            profile_family=family,
            matching_skills=matching,
            missing_skills=missing,
            seniority_fit=seniority_note,
            experience_fit=experience_note,
            location_fit=location_note,
            sponsorship_status=job.sponsorship_status or "unknown",
            sponsorship_note=sponsorship_note,
            concerns=concerns,
            breakdown=breakdown,
        )
        if best is None or result.match_score > best.match_score:
            best = result

    assert best is not None
    if context is not None:
        _apply_context(best, job, context, resume_text, min_score, blocked=_sponsorship(job, prefs)[0] is None)
    best.explanation = explain(best)
    return best


def _apply_context(result: MatchResult, job: JobFacts, context: TargetContext, resume_text: str, min_score: int,
                   blocked: bool) -> None:
    """Blend in the context fit; hard rules (sponsorship unavailable, out-of-scope location) still apply."""
    fit = context_fit(job.title, job.description, context, resume_text)
    outside = result.breakdown.get("location", 0) == 0
    keyword_score = result.match_score
    score = KEYWORD_SHARE * keyword_score + CONTEXT_SHARE * fit.score
    if blocked:
        score = min(score, 40)
    score = int(round(max(0, min(100, score))))
    result.breakdown = {**{k: round(v * KEYWORD_SHARE, 1) for k, v in result.breakdown.items()},
                        "context": round(CONTEXT_SHARE * fit.score, 1)}
    result.match_score = score
    if blocked or outside:
        result.recommendation = "Skip"
    elif score >= min_score:
        result.recommendation = "Apply"
    elif score >= max(40, min_score - 20):
        result.recommendation = "Review"
    else:
        result.recommendation = "Skip"
    result.concerns = [*result.concerns, *fit.concerns]
    result.context = {**fit.to_dict(), "keyword_score": keyword_score}


def explain(result: MatchResult) -> str:
    family = FAMILIES[result.profile_family]["name"]
    parts = [
        f"Score {result.match_score}/100 as a {family} role ({result.recommendation}).",
        "Breakdown: " + ", ".join(f"{key} {value:g}" for key, value in result.breakdown.items()) + ".",
    ]
    if result.matching_skills:
        parts.append("Your resume covers: " + ", ".join(result.matching_skills) + ".")
    if result.missing_skills:
        parts.append("Not found in your resume: " + ", ".join(result.missing_skills) + ".")
    parts.append(f"Seniority: {result.seniority_fit}. Experience: {result.experience_fit}.")
    parts.append(f"Location: {result.location_fit}. Sponsorship: {result.sponsorship_note}.")
    if result.context:
        c = result.context
        parts.append(f"Fit with your target context: {c['score']}/100 (keyword score {c['keyword_score']}).")
        if c["reasons"]:
            parts.append("; ".join(c["reasons"]) + ".")
        if c["concerns"]:
            parts.append("Watch: " + "; ".join(c["concerns"]) + ".")
    return " ".join(parts)
