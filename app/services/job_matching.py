import re
from dataclasses import dataclass


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
    "it", "of", "on", "or", "the", "to", "with", "your", "you", "experience",
    "work", "working", "team", "role", "company", "engineer", "engineering",
}


@dataclass(frozen=True)
class MatchAnalysis:
    match_score: int
    matching_skills: list[str]
    missing_skills: list[str]
    concerns: list[str]
    recommendation: str
    explanation: str


def tokens(value: str) -> set[str]:
    words = re.findall(r"[a-z0-9][a-z0-9+#.]*", value.lower())
    return {
        word[:-1] if len(word) > 3 and word.endswith("s") else word
        for word in words
        if word not in STOP_WORDS
    }


def level(title: str) -> int:
    title = title.lower()
    if re.search(r"\b(intern|junior|jr|entry|graduate|associate)\b", title):
        return 1
    if re.search(r"\b(staff|principal|lead|manager)\b", title):
        return 4
    if re.search(r"\b(director|head|vp|vice president|chief)\b", title):
        return 5
    if re.search(r"\b(senior|sr)\b", title):
        return 3
    return 2


def match_job(
    title: str,
    description: str,
    location: str | None,
    visa_sponsorship: bool | str | None,
    relocation_supported: bool | None,
    profile_skills: list[str],
    target_titles: list[str],
    min_score: int = 70,
) -> MatchAnalysis:
    text_tokens = tokens(f"{title} {description}")
    matching = sorted(skill for skill in profile_skills if skill.lower() in text_tokens)

    title_tokens = [tokens(target) for target in target_titles]
    title_score = max(
        (len(tokens(title) & target) / len(target) if target else 0 for target in title_tokens),
        default=0,
    )
    skill_score = len(matching) / max(len(profile_skills), 1)
    score = round(40 * title_score + 35 * skill_score)
    concerns: list[str] = []
    if location:
        score += 10
    else:
        score -= 10
        concerns.append("Location is unspecified")
    if visa_sponsorship is True or visa_sponsorship == "confirmed":
        score += 10
    elif visa_sponsorship == "possible":
        score += 4
        concerns.append("Visa sponsorship may be available; confirm with the employer")
    elif visa_sponsorship == "unavailable":
        concerns.append("Visa sponsorship is explicitly unavailable")
    elif visa_sponsorship is False:
        concerns.append("No visa sponsorship indicated")
    if relocation_supported is True:
        score += 5
    if level(title) < 3:
        score -= 10
        concerns.append("Position is below a senior level")
    score = max(0, min(100, score))

    recommendation = "Apply" if score >= min_score else ("Review" if score >= max(40, min_score - 20) else "Skip")
    return MatchAnalysis(
        match_score=score,
        matching_skills=matching,
        missing_skills=sorted(skill for skill in profile_skills if skill not in matching),
        concerns=concerns,
        recommendation=recommendation,
        explanation=(
            f"Title similarity: {round(title_score * 100)}%; "
            f"profile skill coverage: {round(skill_score * 100)}%."
        ),
    )
